use strict;
use warnings FATAL => 'all';
use PostgreSQL::Test::Cluster;
use PostgreSQL::Test::Utils;
use Test::More;

# Verify 3-stage [b3 | b2 | lo2] high-dim RaBitQ distance filter cache correctness
# across L2, IP, and Cosine operators and concurrent INSERT/UPDATE/DELETE/VACUUM
# invalidation (blk_gen + optimistic seq lock).

sub make_unit_vec
{
	my ($dim, $seed) = @_;
	my @raw = map { sin($seed * 0.13 + ($_ % 32) * 0.21) + 0.15 * cos($_ * 0.19 - $seed) } (1 .. $dim);
	my $norm = 0.0;
	$norm += $_ * $_ for @raw;
	$norm = sqrt($norm);
	return '[' . join(',', map { sprintf('%.6f', $_ / $norm) } @raw) . ']';
}

my $node = PostgreSQL::Test::Cluster->new('dist_filter_concurrent');
$node->init;
$node->append_conf('postgresql.conf',
	"shared_preload_libraries = 'vectorfast'\nshared_buffers = '32MB'\nhnsw.morph_cache_size = '4MB'\nhnsw.enable_morphcache = off\nautovacuum = off\njit = off\n");
$node->start;

$node->safe_psql('postgres', 'CREATE EXTENSION vectorfast;');
is($node->safe_psql('postgres', 'SELECT calico.status();'), 'calico',
	'distance-filter test node activates Calico');
is($node->safe_psql('postgres', 'SHOW hnsw.morph_cache_size;'), '4MB',
	'hnsw.morph_cache_size GUC configured to 4MB');

$node->safe_psql('postgres', q{
	SELECT setseed(0.424242);
	CREATE SEQUENCE scr_seq START 10000;
	CREATE TABLE items_768 (
		id integer PRIMARY KEY,
		v vector(768) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (sin(i * 0.13 + (j % 32) * 0.21) + (random() - 0.5) * 0.25)::real
				   FROM generate_series(1, 768) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 700) i
	)
	INSERT INTO items_768
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::vector(768)
	FROM raw;
	CREATE INDEX items_768_l2_idx ON items_768 USING hnsw (v vector_l2_ops)
		WITH (m = 16, ef_construction = 64);
	CREATE INDEX items_768_ip_idx ON items_768 USING hnsw (v vector_ip_ops)
		WITH (m = 16, ef_construction = 64);
	CREATE INDEX items_768_cos_idx ON items_768 USING hnsw (v vector_cosine_ops)
		WITH (m = 16, ef_construction = 64);
});

my @ops = ('<->', '<#>', '<=>');
for my $op (@ops)
{
	my $hits_filter = 0;
	my $exact_top1 = 0;
	my $match_off = 0;
	for my $s (1 .. 6)
	{
		my $qv = make_unit_vec(768, $s * 1.31);
		my @seq = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM items_768 ORDER BY v $op '$qv' LIMIT 10;
		}));
		my %truth = map { $_ => 1 } @seq;

		my @off = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_dist_filter = off;
			SET hnsw.ef_search = 96;
			SELECT id FROM items_768 ORDER BY v $op '$qv' LIMIT 10;
		}));
		my %off_set = map { $_ => 1 } @off;

		# First query populates distance filter slots; second exercises hit path.
		my @on = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_dist_filter = on;
			SET hnsw.ef_search = 96;
			SELECT id FROM items_768 ORDER BY v $op '$qv' LIMIT 10;
			SELECT id FROM items_768 ORDER BY v $op '$qv' LIMIT 10;
		}));
		my @on2 = @on[10 .. 19];
		is(scalar(@on2), 10, "distance-filtered $op query $s returns 10 rows");
		$exact_top1++ if defined($on2[0]) && defined($seq[0]) && $on2[0] eq $seq[0];
		$hits_filter += scalar grep { exists $truth{$_} } @on2;
		$match_off += scalar grep { exists $off_set{$_} } @on2;
	}
	cmp_ok($match_off / 60, '>=', 0.95, "distance-filtered top-10 matches unfiltered >= 0.95 for $op");
	cmp_ok($hits_filter / 60, '>=', 0.90, "distance-filtered recall $op >= 0.90");
	cmp_ok($exact_top1, '>=', 5, "distance-filtered top-1 accuracy $op >= 5/6");
}

my $q768 = make_unit_vec(768, 9.73);
my $rand768_expr = "ARRAY[" . join(',', map { '(random() - 0.5)::real' } (1 .. 768)) . "]::vector(768)";

$node->pgbench(
	'--no-vacuum --client=6 --jobs=3 --time=5',
	0,
	[qr{actually processed}],
	[qr{^$}],
	'6-client concurrent INSERT/UPDATE/DELETE/VACUUM + distance-filtered L2/IP/Cosine scans',
	{
		'052_insert@60' => "INSERT INTO items_768 (id, v) VALUES (nextval('scr_seq'), l2_normalize($rand768_expr));",
		'052_update@40' => "UPDATE items_768 SET v = l2_normalize($rand768_expr) WHERE id = 1 + floor(random() * 500)::int;",
		'052_delete@40' => "DELETE FROM items_768 WHERE id = (SELECT id FROM items_768 WHERE id > 300 ORDER BY random() LIMIT 1);",
		'052_vacuum@6'  => "VACUUM items_768;",
		'052_l2@120'    => "SET enable_seqscan = off; SET hnsw.enable_dist_filter = on; SET hnsw.ef_search = 48; WITH r AS (SELECT id FROM items_768 ORDER BY v <-> '$q768' LIMIT 10) SELECT 1 / CASE WHEN count(*) = 10 AND count(DISTINCT id) = 10 THEN 1 ELSE 0 END FROM r;",
		'052_ip@120'    => "SET enable_seqscan = off; SET hnsw.enable_dist_filter = on; SET hnsw.ef_search = 48; WITH r AS (SELECT id FROM items_768 ORDER BY v <#> '$q768' LIMIT 10) SELECT 1 / CASE WHEN count(*) = 10 AND count(DISTINCT id) = 10 THEN 1 ELSE 0 END FROM r;",
		'052_cos@120'   => "SET enable_seqscan = off; SET hnsw.enable_dist_filter = on; SET hnsw.ef_search = 48; WITH r AS (SELECT id FROM items_768 ORDER BY v <=> '$q768' LIMIT 10) SELECT 1 / CASE WHEN count(*) = 10 AND count(DISTINCT id) = 10 THEN 1 ELSE 0 END FROM r;"
	}
);

is($node->safe_psql('postgres',
	"SELECT (calico.pool_statistics()->>'mapping_mismatches')::bigint;"),
	'0', 'concurrent distance-filtered workload leaves 0 Calico mapping mismatches');

for my $op (@ops)
{
	my $hits = 0;
	for my $s (1 .. 4)
	{
		my $qv = make_unit_vec(768, $s * 2.17 + 0.5);
		my %truth = map { $_ => 1 } split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM items_768 ORDER BY v $op '$qv' LIMIT 10;
		}));
		my @got = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_dist_filter = on;
			SET hnsw.ef_search = 64;
			SELECT id FROM items_768 ORDER BY v $op '$qv' LIMIT 10;
		}));
		is(scalar(@got), 10, "post-stress distance-filtered $op seed $s returns 10 rows");
		$hits += scalar grep { exists $truth{$_} } @got;
	}
	cmp_ok($hits / 40, '>=', 0.90, "post-stress distance-filtered recall $op >= 0.90");
}

$node->stop;

# Subtest 2: Auto-sized (~20% of shared_buffers) + OOM buffer eviction with io_uring.
my $oom_node = PostgreSQL::Test::Cluster->new('dist_filter_oom');
$oom_node->init;
$oom_node->append_conf('postgresql.conf',
	"shared_preload_libraries = 'vectorfast'\nshared_buffers = '8MB'\nhnsw.morph_cache_size = -1\nhnsw.enable_morphcache = off\nautovacuum = off\njit = off\n");
$oom_node->start;

$oom_node->safe_psql('postgres', 'CREATE EXTENSION vectorfast;');
is($oom_node->safe_psql('postgres', 'SELECT calico.status();'), 'calico',
	'OOM distance-filter test node activates Calico');
is($oom_node->safe_psql('postgres', 'SHOW hnsw.morph_cache_size;'), '-1',
	'OOM node uses auto 20% MorphCache budget (-1)');

$oom_node->safe_psql('postgres', q{
	SELECT setseed(0.737373);
	CREATE TABLE items_1024 (
		id integer PRIMARY KEY,
		v vector(1024) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (cos(i * 0.17 + (j % 40) * 0.19) + (random() - 0.5) * 0.30)::real
				   FROM generate_series(1, 1024) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 1600) i
	)
	INSERT INTO items_1024
	SELECT i,
		   ARRAY(
			   SELECT (val / sqrt(norm_sq))::real
			   FROM unnest(a) AS val,
					LATERAL (SELECT sum(x * x) AS norm_sq FROM unnest(a) AS x) n
		   )::vector(1024)
	FROM raw;
	CREATE INDEX items_1024_cos_idx ON items_1024 USING hnsw (v vector_cosine_ops)
		WITH (m = 16, ef_construction = 64);
});

my $oom_hits = 0;
my $oom_top1 = 0;
for my $s (1 .. 8)
{
	my $qv = make_unit_vec(1024, $s * 1.91 + 0.3);
	my @seq = split("\n", $oom_node->safe_psql('postgres', qq{
		SET enable_seqscan = on;
		SET enable_indexscan = off;
		SELECT id FROM items_1024 ORDER BY v <=> '$qv' LIMIT 10;
	}));
	my %truth = map { $_ => 1 } @seq;
	# Run twice to exercise both cold io_uring fault-in + insert and OOM filter hits.
	my @got = split("\n", $oom_node->safe_psql('postgres', qq{
		SET enable_seqscan = off;
		SET hnsw.enable_dist_filter = on;
		SET hnsw.ef_search = 80;
		SELECT id FROM items_1024 ORDER BY v <=> '$qv' LIMIT 10;
		SELECT id FROM items_1024 ORDER BY v <=> '$qv' LIMIT 10;
	}));
	my @got2 = @got[10 .. 19];
	is(scalar(@got2), 10, "OOM io_uring distance-filtered cosine query $s returns 10 rows");
	$oom_top1++ if defined($got2[0]) && defined($seq[0]) && $got2[0] eq $seq[0];
	$oom_hits += scalar grep { exists $truth{$_} } @got2;
}
cmp_ok($oom_hits / 80, '>=', 0.90, 'OOM io_uring distance-filtered cosine recall >= 0.90');
cmp_ok($oom_top1, '>=', 6, 'OOM io_uring distance-filtered cosine top-1 accuracy >= 6/8');
is($oom_node->safe_psql('postgres',
	"SELECT (calico.pool_statistics()->>'mapping_mismatches')::bigint;"),
	'0', 'OOM io_uring distance-filtered queries leave 0 Calico mapping mismatches');

# Subtest 3: Adaptive variable-stride halfvec(3072) & vector(384) fast path + distance filter.
$oom_node->safe_psql('postgres', q{
	SELECT setseed(0.30723072);
	CREATE TABLE items_hv3072 (
		id integer PRIMARY KEY,
		v halfvec(3072) NOT NULL
	) WITH (autovacuum_enabled = false);
	WITH raw AS (
		SELECT i,
			   ARRAY(
				   SELECT (sin(i * 0.11 + (j % 64) * 0.17) + (random() - 0.5) * 0.25)::real
				   FROM generate_series(1, 3072) j
				   WHERE i > 0
			   ) AS a
		FROM generate_series(1, 240) i
	)
	INSERT INTO items_hv3072
	SELECT i,
		   l2_normalize(a::halfvec(3072))
	FROM raw;
	CREATE INDEX items_hv3072_cos_idx ON items_hv3072 USING hnsw (v halfvec_cosine_ops)
		WITH (m = 16, ef_construction = 64);
	CREATE INDEX items_hv3072_l2_idx ON items_hv3072 USING hnsw (v halfvec_l2_ops)
		WITH (m = 16, ef_construction = 64);
	ANALYZE items_hv3072;
});

for my $op ('<=>', '<->')
{
	my $hv_hits = 0;
	for my $s (1 .. 4)
	{
		my $qv = make_unit_vec(3072, $s * 1.47 + 0.2);
		my @seq = split("\n", $oom_node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM items_hv3072 ORDER BY v $op '$qv'::halfvec(3072) LIMIT 10;
		}));
		my %truth = map { $_ => 1 } @seq;
		my @got = split("\n", $oom_node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_dist_filter = on;
			SET hnsw.ef_search = 64;
			SELECT id FROM items_hv3072 ORDER BY v $op '$qv'::halfvec(3072) LIMIT 10;
			SELECT id FROM items_hv3072 ORDER BY v $op '$qv'::halfvec(3072) LIMIT 10;
		}));
		my @got2 = @got[10 .. 19];
		is(scalar(@got2), 10, "halfvec(3072) distance-filtered $op query $s returns 10 rows");
		$hv_hits += scalar grep { exists $truth{$_} } @got2;
	}
	cmp_ok($hv_hits / 40, '>=', 0.90, "halfvec(3072) distance-filtered $op recall >= 0.90");
}

my $qv3072 = make_unit_vec(3072, 7.77);
my $df_hits_after = $oom_node->safe_psql('postgres', qq{
	SET enable_seqscan = off;
	SET hnsw.enable_dist_filter = on;
	SET hnsw.ef_search = 64;
	SELECT count(*) FROM (SELECT id FROM items_hv3072 ORDER BY v <=> '$qv3072'::halfvec(3072) LIMIT 10) s1;
	SELECT count(*) FROM (SELECT id FROM items_hv3072 ORDER BY v <=> '$qv3072'::halfvec(3072) LIMIT 10) s2;
	SELECT (calico.pool_statistics()->'dist_filter'->>'cache_hits')::bigint;
});
my @df_lines = split("\n", $df_hits_after);
cmp_ok($df_lines[-1], '>', 0, 'halfvec(3072) queries record positive dist_filter cache_hits in same session');

# Multi-dimension coexistence test: 384d (Regime A: 4-bit L1, 5 bricks) + 960d (Regime B: 2-bit L1+L2, 5 bricks)
# sharing the same slab-class groups alongside 3072d (Regime C: 7 bricks).
$oom_node->safe_psql('postgres', q{
	CREATE TABLE items_d384 (id integer PRIMARY KEY, v vector(384) NOT NULL) WITH (autovacuum_enabled = false);
	INSERT INTO items_d384
	SELECT i, l2_normalize(ARRAY(SELECT (sin(i * 0.13 + (j % 32) * 0.21) + (random() - 0.5) * 0.2)::real FROM generate_series(1, 384) j)::vector(384))
	FROM generate_series(1, 200) i;
	CREATE INDEX items_d384_idx ON items_d384 USING hnsw (v vector_cosine_ops) WITH (m = 16, ef_construction = 64);

	CREATE TABLE items_d960 (id integer PRIMARY KEY, v vector(960) NOT NULL) WITH (autovacuum_enabled = false);
	INSERT INTO items_d960
	SELECT i, l2_normalize(ARRAY(SELECT (cos(i * 0.17 + (j % 48) * 0.19) + (random() - 0.5) * 0.2)::real FROM generate_series(1, 960) j)::vector(960))
	FROM generate_series(1, 200) i;
	CREATE INDEX items_d960_idx ON items_d960 USING hnsw (v vector_l2_ops) WITH (m = 16, ef_construction = 64);
	ANALYZE items_d384;
	ANALYZE items_d960;
});

my $qv384 = make_unit_vec(384, 3.14);
my $qv960 = make_unit_vec(960, 2.71);
my @seq384 = split("\n", $oom_node->safe_psql('postgres', qq{SET enable_seqscan = on; SET enable_indexscan = off; SELECT id FROM items_d384 ORDER BY v <=> '$qv384'::vector(384) LIMIT 10;}));
my @seq960 = split("\n", $oom_node->safe_psql('postgres', qq{SET enable_seqscan = on; SET enable_indexscan = off; SELECT id FROM items_d960 ORDER BY v <-> '$qv960'::vector(960) LIMIT 10;}));
my %t384 = map { $_ => 1 } @seq384;
my %t960 = map { $_ => 1 } @seq960;

my @mix = split("\n", $oom_node->safe_psql('postgres', qq{
	SET enable_seqscan = off;
	SET hnsw.enable_dist_filter = on;
	SET hnsw.ef_search = 64;
	SELECT id FROM items_d384 ORDER BY v <=> '$qv384'::vector(384) LIMIT 10;
	SELECT id FROM items_d960 ORDER BY v <-> '$qv960'::vector(960) LIMIT 10;
	SELECT id FROM items_hv3072 ORDER BY v <=> '$qv3072'::halfvec(3072) LIMIT 10;
	SELECT id FROM items_d384 ORDER BY v <=> '$qv384'::vector(384) LIMIT 10;
	SELECT id FROM items_d960 ORDER BY v <-> '$qv960'::vector(960) LIMIT 10;
}));
my @got384 = @mix[30 .. 39];
my @got960 = @mix[40 .. 49];
my $h384 = scalar grep { exists $t384{$_} } @got384;
my $h960 = scalar grep { exists $t960{$_} } @got960;
cmp_ok($h384, '>=', 9, '384d (Regime A 4-bit L1) recall >= 9/10 when coexisting with 960d and 3072d');
cmp_ok($h960, '>=', 9, '960d (Regime B 2-bit L1+L2) recall >= 9/10 when coexisting with 384d and 3072d');

$oom_node->stop;
done_testing();
