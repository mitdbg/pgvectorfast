use strict;
use warnings FATAL => 'all';
use PostgreSQL::Test::Cluster;
use PostgreSQL::Test::Utils;
use Test::More;

# Comprehensive TAP test for the Unified MorphCache cache (hnsw.enable_morphcache):
#   1. 1024d clustered vectors across L2 (<->), Cosine (<=>), and IP (<#>)
#   2. 256d isotropic vectors (Energy Gate r=0 fallback) & 1536d halfvec (F16C)
#   3. Dynamic runtime switching (hnsw.enable_morphcache = on <-> off with dist_filter modes)
#   4. Tight-RAM ring wraparound (1MB cache -> CLOCK tail-sweep rescue & demotion)
#   5. Concurrent INSERT / DELETE / VACUUM + MorphCache queries (blk_gen coherence)

sub make_clustered_vec
{
	my ($dim, $seed) = @_;
	my @raw;
	for my $j (1 .. $dim)
	{
		my $base = ($j <= 24) ? (2.5 * sin($seed * 0.11 + $j * 0.37)) : 0.0;
		my $noise = 0.08 * sin($seed * 1.73 + $j * 0.53);
		push @raw, $base + $noise;
	}
	my $norm = 0.0;
	$norm += $_ * $_ for @raw;
	$norm = sqrt($norm);
	return '[' . join(',', map { sprintf('%.6f', $_ / $norm) } @raw) . ']';
}

sub make_iso_vec
{
	my ($dim, $seed) = @_;
	my @raw;
	for my $j (1 .. $dim)
	{
		push @raw, sin($seed * 19.31 + $j * 7.13) + 0.5 * cos($seed * 3.77 - $j * 11.91);
	}
	my $norm = 0.0;
	$norm += $_ * $_ for @raw;
	$norm = sqrt($norm);
	return '[' . join(',', map { sprintf('%.6f', $_ / $norm) } @raw) . ']';
}

my $node = PostgreSQL::Test::Cluster->new('morphcache');
$node->init;
$node->append_conf('postgresql.conf',
	"shared_preload_libraries = 'vectorfast'\nshared_buffers = '32MB'\nhnsw.morph_cache_size = '8MB'\nautovacuum = off\njit = off\n");
$node->start;

$node->safe_psql('postgres', 'CREATE EXTENSION vectorfast;');
is($node->safe_psql('postgres', 'SELECT calico.status();'), 'calico',
	'morphcache node activates Calico');

# Default switch must be on
is($node->safe_psql('postgres', 'SHOW hnsw.enable_morphcache;'), 'on',
	'hnsw.enable_morphcache defaults to on');

# 1. Build 1024d clustered table + L2/Cosine/IP indexes, 256d isotropic, 1536d halfvec
$node->safe_psql('postgres', q{
	SELECT setseed(0.314159);
	CREATE SEQUENCE rb_seq START 10000;
	CREATE TABLE items_1024 (
		id integer PRIMARY KEY,
		v vector(1024) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (
					   CASE WHEN j <= 24 THEN 2.5 * sin(i * 0.11 + j * 0.37) ELSE 0.0 END
					   + 0.08 * sin(i * 1.73 + j * 0.53)
					   + (random() - 0.5) * 0.05
				   )::real
				   FROM generate_series(1, 1024) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 700) i
	)
	INSERT INTO items_1024
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::vector(1024)
	FROM raw;
	CREATE INDEX items_1024_l2_idx ON items_1024 USING hnsw (v vector_l2_ops)
		WITH (m = 16, ef_construction = 64);
	CREATE INDEX items_1024_cos_idx ON items_1024 USING hnsw (v vector_cosine_ops)
		WITH (m = 16, ef_construction = 64);
	CREATE INDEX items_1024_ip_idx ON items_1024 USING hnsw (v vector_ip_ops)
		WITH (m = 16, ef_construction = 64);

	SELECT setseed(0.271828);
	CREATE TABLE items_256_iso (
		id integer PRIMARY KEY,
		v vector(256) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (sin(i * 19.31 + j * 7.13) + 0.5 * cos(i * 3.77 - j * 11.91) + (random() - 0.5) * 0.4)::real
				   FROM generate_series(1, 256) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 600) i
	)
	INSERT INTO items_256_iso
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::vector(256)
	FROM raw;
	CREATE INDEX items_256_cos_idx ON items_256_iso USING hnsw (v vector_cosine_ops)
		WITH (m = 16, ef_construction = 64);

	CREATE TABLE items_1536_hv (
		id integer PRIMARY KEY,
		v halfvec(1536) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (
					   CASE WHEN j <= 24 THEN 2.5 * sin(i * 0.11 + j * 0.37) ELSE 0.0 END
					   + 0.08 * sin(i * 1.73 + j * 0.53)
				   )::real
				   FROM generate_series(1, 1536) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 600) i
	)
	INSERT INTO items_1536_hv
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::halfvec(1536)
	FROM raw;
	CREATE INDEX items_1536_hv_cos_idx ON items_1536_hv USING hnsw (v halfvec_cosine_ops)
		WITH (m = 16, ef_construction = 64);
	CREATE TABLE items_784_l2 (
		id integer PRIMARY KEY,
		v vector(784) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (
					   1.5
					   + CASE WHEN j <= 32 THEN 2.0 * sin(i * 0.17 + j * 0.41) ELSE 0.0 END
					   + 0.15 * sin(i * 1.37 + j * 0.59)
					   + (random() - 0.5) * 0.08
				   )::real
				   FROM generate_series(1, 784) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 700) i
	)
	INSERT INTO items_784_l2 SELECT i, a::vector(784) FROM raw;
	CREATE INDEX items_784_l2_idx ON items_784_l2 USING hnsw (v vector_l2_ops)
		WITH (m = 16, ef_construction = 64);
});

# 2a. Verify non-multiple-of-256 784d non-centered L2 (dot_x_mu fix + dense 16B tail chunk + masked SIMD)
{
	my $hits = 0;
	my $top1 = 0;
	for my $s (1 .. 6)
	{
		my @raw;
		for my $j (1 .. 784)
		{
			my $base = 1.5 + (($j <= 32) ? (2.0 * sin($s * 2.31 * 0.17 + $j * 0.41)) : 0.0);
			push @raw, $base + 0.15 * sin($s * 2.31 * 1.37 + $j * 0.59);
		}
		my $qv = '[' . join(',', map { sprintf('%.6f', $_) } @raw) . ']';
		my @truth = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM items_784_l2 ORDER BY v <-> '$qv' LIMIT 10;
		}));
		my %truth_set = map { $_ => 1 } @truth;

		my @res = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_morphcache = on;
			SET hnsw.ef_search = 96;
			SELECT id FROM items_784_l2 ORDER BY v <-> '$qv' LIMIT 10;
			SELECT id FROM items_784_l2 ORDER BY v <-> '$qv' LIMIT 10;
		}));
		my @res2 = @res[10 .. 19];
		is(scalar(@res2), 10, "morphcache 784d L2 q=$s returns 10 rows");
		$top1++ if defined($res2[0]) && defined($truth[0]) && $res2[0] eq $truth[0];
		$hits += scalar grep { exists $truth_set{$_} } @res2;
	}
	cmp_ok($hits / 60, '>=', 0.95, 'morphcache 784d non-centered L2 recall >= 0.95 (dot_x_mu + zero-pad tail)');
	cmp_ok($top1, '>=', 5, 'morphcache 784d non-centered L2 top-1 >= 5/6');
}

# 2. Verify 1024d recall across L2, Cosine, IP + cache hits & Adj hits
for my $op ('<->', '<=>', '<#>')
{
	my $hits = 0;
	my $top1 = 0;
	for my $s (1 .. 5)
	{
		my $qv = make_clustered_vec(1024, $s * 2.17);
		my @truth = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM items_1024 ORDER BY v $op '$qv' LIMIT 10;
		}));
		my %truth_set = map { $_ => 1 } @truth;

		my @res = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_morphcache = on;
			SET hnsw.ef_search = 96;
			SELECT id FROM items_1024 ORDER BY v $op '$qv' LIMIT 10;
			SELECT id FROM items_1024 ORDER BY v $op '$qv' LIMIT 10;
		}));
		my @res2 = @res[10 .. 19];
		is(scalar(@res2), 10, "morphcache op=$op q=$s returns 10 rows");
		$top1++ if defined($res2[0]) && defined($truth[0]) && $res2[0] eq $truth[0];
		$hits += scalar grep { exists $truth_set{$_} } @res2;
	}
	cmp_ok($hits / 50, '>=', 0.90, "morphcache op=$op 1024d recall >= 0.90");
	cmp_ok($top1, '>=', 4, "morphcache op=$op 1024d top-1 >= 4/5");
}

# 3. Verify 256d isotropic & 1536d halfvec
for my $tc (
	{ table => 'items_256_iso', dim => 256, mk => \&make_iso_vec, label => '256d isotropic' },
	{ table => 'items_1536_hv', dim => 1536, mk => \&make_clustered_vec, label => '1536d halfvec' }
)
{
	my $hits = 0;
	for my $s (1 .. 5)
	{
		my $qv = $tc->{mk}->($tc->{dim}, $s * 3.11);
		my @truth = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
		}));
		my %truth_set = map { $_ => 1 } @truth;

		my @res = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_morphcache = on;
			SET hnsw.ef_search = 96;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
		}));
		my @res2 = @res[10 .. 19];
		$hits += scalar grep { exists $truth_set{$_} } @res2;
	}
	cmp_ok($hits / 50, '>=', 0.90, "morphcache $tc->{label} recall >= 0.90");
}

# 4. Verify telemetry counters (code_hits, adj_hits, l2_promotions after warmup)
my $stats_out = $node->safe_psql('postgres', q{
	SET enable_seqscan = off;
	SET hnsw.enable_morphcache = on;
	SET hnsw.ef_search = 64;
	DO $$
	DECLARE
		qv vector(1024);
		dummy int;
	BEGIN
		SELECT v INTO qv FROM items_1024 WHERE id = 1;
		FOR i IN 1 .. 40 LOOP
			SELECT count(*) INTO dummy FROM (
				SELECT id FROM items_1024 ORDER BY v <=> qv LIMIT 10
			) t;
		END LOOP;
	END $$;
	SELECT
		(s->'morphcache'->>'queries')::bigint,
		(s->'morphcache'->>'code_hits')::bigint,
		(s->'morphcache'->>'adj_hits')::bigint,
		(s->'morphcache'->>'l2_promotions')::bigint,
		(s->'morphcache'->>'target_tier')::int,
		(s->'morphcache'->>'avg_adj_bytes')::int
	FROM (SELECT calico.pool_statistics() AS s) q;
});
my ($rb_q, $rb_chits, $rb_ahits, $rb_l2p, $rb_ttier, $rb_adjb) = split(/\|/, $stats_out);
cmp_ok($rb_q, '>=', 40, 'morphcache executed >= 40 queries');
cmp_ok($rb_chits, '>', 0, 'morphcache achieved code_hits > 0');
cmp_ok($rb_ahits, '>', 0, 'morphcache achieved adj_hits > 0');
cmp_ok($rb_l2p, '>', 0, 'morphcache triggered piggyback L2 promotions after warmup');
ok($rb_ttier >= 0 && $rb_ttier <= 2, 'stateless noise-vs-gap target_tier in [Q25..L1] for 1024d');
cmp_ok($rb_adjb, '>', 0, 'MorphCache tracks positive avg_adj_bytes');

# 4b. Multi-block 4-bit adaptive PCA test (768d with 48 moderate principal components + isotropic noise)
$node->safe_psql('postgres', q{
	SELECT setseed(0.424242);
	CREATE TABLE items_768_mb (
		id integer PRIMARY KEY,
		v vector(768) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (
					   CASE WHEN j <= 48 THEN 0.95 * sin(i * (0.07 + j * 0.013) + j * 0.61) ELSE 0.0 END
					   + 0.14 * sin(i * 1.97 + j * 0.73)
					   + (random() - 0.5) * 0.18
				   )::real
				   FROM generate_series(1, 768) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 700) i
	)
	INSERT INTO items_768_mb
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::vector(768)
	FROM raw;
	CREATE INDEX items_768_mb_cos_idx ON items_768_mb USING hnsw (v vector_cosine_ops)
		WITH (m = 16, ef_construction = 64);
});
{
	my $hits_mb = 0;
	for my $s (1 .. 5)
	{
		my @raw;
		for my $j (1 .. 768)
		{
			my $b = ($j <= 48) ? (0.95 * sin($s * 3.7 * (0.07 + $j * 0.013) + $j * 0.61)) : 0.0;
			push @raw, $b + 0.14 * sin($s * 3.7 * 1.97 + $j * 0.73);
		}
		my $norm = 0.0;
		$norm += $_ * $_ for @raw;
		$norm = sqrt($norm);
		my $qv = '[' . join(',', map { sprintf('%.6f', $_ / $norm) } @raw) . ']';

		my @truth = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM items_768_mb ORDER BY v <=> '$qv' LIMIT 10;
		}));
		my %truth_set = map { $_ => 1 } @truth;

		my @res = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_morphcache = on;
			SET hnsw.ef_search = 96;
			SELECT id FROM items_768_mb ORDER BY v <=> '$qv' LIMIT 10;
			SELECT id FROM items_768_mb ORDER BY v <=> '$qv' LIMIT 10;
		}));
		my @res2 = @res[10 .. 19];
		$hits_mb += scalar grep { exists $truth_set{$_} } @res2;
	}
	cmp_ok($hits_mb / 50, '>=', 0.90, 'morphcache 768d multi-block 4-bit adaptive PCA recall >= 0.90');
}

# 5. Dynamic runtime mode switching (morphcache <-> morphcache <-> bitplane <-> morphcache)
my $qv_sw = make_clustered_vec(1024, 9.91);
my @sw_truth = split("\n", $node->safe_psql('postgres', qq{
	SET enable_seqscan = on;
	SET enable_indexscan = off;
	SELECT id FROM items_1024 ORDER BY v <=> '$qv_sw' LIMIT 10;
}));
my %sw_set = map { $_ => 1 } @sw_truth;

for my $step (
	"SET hnsw.enable_morphcache = off; SET hnsw.dist_filter_mode = 'morphcache';",
	"SET hnsw.enable_morphcache = on;",
	"SET hnsw.enable_morphcache = off; SET hnsw.dist_filter_mode = 'bitplane';",
	"SET hnsw.enable_morphcache = on;"
)
{
	my @res = split("\n", $node->safe_psql('postgres', qq{
		SET enable_seqscan = off;
		SET hnsw.ef_search = 96;
		$step
		SELECT id FROM items_1024 ORDER BY v <=> '$qv_sw' LIMIT 10;
		SELECT id FROM items_1024 ORDER BY v <=> '$qv_sw' LIMIT 10;
	}));
	my @res2 = @res[10 .. 19];
	my $h = scalar grep { exists $sw_set{$_} } @res2;
	cmp_ok($h, '>=', 9, "dynamic switch step recalls >= 9/10 ($step)");
}

# 6. DELETE + VACUUM coherence check (never return deleted rows, never error)
$node->safe_psql('postgres', q{
	SET enable_seqscan = off;
	SET hnsw.enable_morphcache = on;
	SET hnsw.ef_search = 64;
	SELECT id FROM items_1024 ORDER BY v <=> (SELECT v FROM items_1024 WHERE id = 5) LIMIT 10;
});
$node->safe_psql('postgres', 'DELETE FROM items_1024 WHERE id <= 50; VACUUM items_1024;');
my $del_cnt = $node->safe_psql('postgres', qq{
	SET enable_seqscan = off;
	SET hnsw.enable_morphcache = on;
	SET hnsw.ef_search = 96;
	WITH r AS (
		SELECT id FROM items_1024 ORDER BY v <=> '$qv_sw' LIMIT 20
	)
	SELECT count(*) FROM r WHERE id <= 50;
});
is($del_cnt, '0', 'morphcache returns 0 deleted rows after DELETE + VACUUM');

# 7. Concurrent INSERT + mixed MorphCache & DistFilter scans under pgbench
my $q1024 = make_clustered_vec(1024, 5.55);
my $shift_vec_expr = "ARRAY(SELECT (CASE WHEN j > 512 AND j <= 544 THEN 3.0 * cos(j * 0.41 + random()) ELSE 0.05 * (random() - 0.5) END)::real FROM generate_series(1, 1024) j)::real[]::vector(1024)";
$node->pgbench(
	'--no-vacuum --client=4 --jobs=2 --time=4',
	0,
	[qr{actually processed}],
	[qr{^$}],
	'4-client concurrent DML + MorphCache scans',
	{
		'055_insert@40' => "INSERT INTO items_1024 (id, v) VALUES (nextval('rb_seq'), l2_normalize($shift_vec_expr));",
		'055_rb_scan@100' => "SET enable_seqscan = off; SET hnsw.enable_morphcache = on; SET hnsw.ef_search = 64; WITH r AS (SELECT id FROM items_1024 ORDER BY v <=> '$q1024' LIMIT 5) SELECT 1 / CASE WHEN count(*) = 5 THEN 1 ELSE 0 END FROM r;"
	});

$node->stop;

# 8. Tight-RAM ring wraparound & CLOCK tail-sweep rescue test (1MB cache!)
my $tiny = PostgreSQL::Test::Cluster->new('morphcache_wrap');
$tiny->init;
$tiny->append_conf('postgresql.conf',
	"shared_preload_libraries = 'vectorfast'\nshared_buffers = '16MB'\nhnsw.morph_cache_size = '1MB'\nautovacuum = off\njit = off\n");
$tiny->start;
$tiny->safe_psql('postgres', 'CREATE EXTENSION vectorfast;');
is($tiny->safe_psql('postgres', 'SHOW hnsw.morph_cache_size;'), '1MB',
	'hnsw.morph_cache_size GUC accepts PostgreSQL memory units (1MB)');
$tiny->safe_psql('postgres', q{
	SELECT setseed(0.77777);
	CREATE TABLE wrap_1024 (
		id integer PRIMARY KEY,
		v vector(1024) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (
					   CASE WHEN j <= 24 THEN 2.5 * sin(i * 0.13 + j * 0.29) ELSE 0.0 END
					   + 0.08 * sin(i * 1.91 + j * 0.47)
					   + (random() - 0.5) * 0.05
				   )::real
				   FROM generate_series(1, 1024) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 4500) i
	)
	INSERT INTO wrap_1024
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::vector(1024)
	FROM raw;
	CREATE INDEX wrap_1024_idx ON wrap_1024 USING hnsw (v vector_cosine_ops)
		WITH (m = 16, ef_construction = 64);
});

my $wrap_hits = 0;
for my $s (1 .. 15)
{
	my $qv = make_clustered_vec(1024, $s * 1.37);
	my @truth = split("\n", $tiny->safe_psql('postgres', qq{
		SET enable_seqscan = on;
		SET enable_indexscan = off;
		SELECT id FROM wrap_1024 ORDER BY v <=> '$qv' LIMIT 10;
	}));
	my %truth_set = map { $_ => 1 } @truth;

	my @res = split("\n", $tiny->safe_psql('postgres', qq{
		SET enable_seqscan = off;
		SET hnsw.enable_morphcache = on;
		SET hnsw.ef_search = 96;
		SELECT id FROM wrap_1024 ORDER BY v <=> '$qv' LIMIT 10;
	}));
	$wrap_hits += scalar grep { exists $truth_set{$_} } @res;
}
cmp_ok($wrap_hits / 150, '>=', 0.90, 'tight 1MB ring wraparound recall >= 0.90');

my $wrap_stats = $tiny->safe_psql('postgres', q{
	SET enable_seqscan = off;
	SET hnsw.enable_morphcache = on;
	SET hnsw.ef_search = 96;
	DO $$
	DECLARE
		r record;
		dummy int;
	BEGIN
		FOR r IN SELECT v FROM wrap_1024 WHERE id <= 60 LOOP
			SELECT count(*) INTO dummy FROM (
				SELECT id FROM wrap_1024 ORDER BY v <=> r.v LIMIT 10
			) t;
		END LOOP;
	END $$;
	SELECT
		(s->'morphcache'->>'rescues')::bigint,
		(s->'morphcache'->>'code_hits')::bigint,
		(s->'morphcache'->>'adj_hits')::bigint,
		(s->'morphcache'->>'subbit_evals')::bigint,
		(s->'morphcache'->>'demotions')::bigint,
		(s->'morphcache'->>'tier_promotions')::bigint,
		(s->'morphcache'->>'target_tier')::int,
		(s->'morphcache'->>'zero_reencode_reuses')::bigint
	FROM (SELECT calico.pool_statistics() AS s) q;
});
my ($w_rescues, $w_chits, $w_ahits, $w_subev, $w_demo, $w_tpromo, $w_ttier, $w_zre) = split(/\|/, $wrap_stats);
cmp_ok($w_rescues, '>', 0, 'tight 1MB ring exercised tail-sweep CLOCK rescue (rescues > 0)');
cmp_ok($w_chits, '>', 0, 'tight 1MB ring achieved code_hits > 0');
cmp_ok($w_ahits, '>', 0, 'tight 1MB ring achieved adj_hits > 0');
cmp_ok($w_subev, '>', 0, 'tight 1MB 1024d ring engaged Adaptive Precision Tiering (subbit_evals > 0)');
cmp_ok($w_demo, '>', 0, 'tight 1MB 1024d ring performed zero-I/O CLOCK demotions (demotions > 0)');
cmp_ok($w_tpromo, '>', 0, 'tight 1MB 1024d ring performed piggyback tier promotions (tier_promotions > 0)');
cmp_ok($w_ttier, '<', 2, 'tight 1MB noise-vs-gap policy selected sub-bit target_tier (Q50/Q25)');
cmp_ok($w_zre, '>', 0, 'tight 1MB ring exercised zero-re-encode payload reuse (zero_reencode_reuses > 0)');

# 8b. Verify small-beam frontier_gap guard (ef_search = 16 <= core_k) does not oscillate target_tier back to L1
my $small_beam_tier = $tiny->safe_psql('postgres', q{
	SET enable_seqscan = off;
	SET hnsw.enable_morphcache = on;
	SET hnsw.ef_search = 16;
	DO $$
	DECLARE
		r record;
		dummy int;
	BEGIN
		FOR r IN SELECT v FROM wrap_1024 WHERE id BETWEEN 61 AND 100 LOOP
			SELECT count(*) INTO dummy FROM (
				SELECT id FROM wrap_1024 ORDER BY v <=> r.v LIMIT 10
			) t;
		END LOOP;
	END $$;
	SELECT (calico.pool_statistics()->'morphcache'->>'target_tier')::int;
});
cmp_ok($small_beam_tier, '<', 2, 'small-beam ef=16 frontier_gap guard prevents over-promotion back to L1');

# 9. Verify 256d under tight 1MB wraparound NEVER engages sub-bit tiering (subbit_evals == 0)
$tiny->safe_psql('postgres', q{
	SELECT setseed(0.55555);
	CREATE TABLE wrap_256 (
		id integer PRIMARY KEY,
		v vector(256) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (sin(i * 17.3 + j * 5.9) + (random() - 0.5) * 0.5)::real
				   FROM generate_series(1, 256) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 3500) i
	)
	INSERT INTO wrap_256
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::vector(256)
	FROM raw;
	CREATE INDEX wrap_256_idx ON wrap_256 USING hnsw (v vector_cosine_ops)
		WITH (m = 16, ef_construction = 64);
});
my $sub256_delta = $tiny->safe_psql('postgres', q{
	SET enable_seqscan = off;
	SET hnsw.enable_morphcache = on;
	SET hnsw.ef_search = 64;
	CREATE TEMP TABLE t_s0 AS SELECT (calico.pool_statistics()->'morphcache'->>'subbit_evals')::bigint AS se;
	DO $$
	DECLARE
		r record;
		dummy int;
	BEGIN
		FOR r IN SELECT v FROM wrap_256 WHERE id <= 40 LOOP
			SELECT count(*) INTO dummy FROM (
				SELECT id FROM wrap_256 ORDER BY v <=> r.v LIMIT 10
			) t;
		END LOOP;
	END $$;
	SELECT ((calico.pool_statistics()->'morphcache'->>'subbit_evals')::bigint - (SELECT se FROM t_s0));
});
is($sub256_delta, '0', '256d tight wraparound keeps subbit_evals == 0 (sub-bit disabled for padded < 512)');

$tiny->stop;
done_testing();
