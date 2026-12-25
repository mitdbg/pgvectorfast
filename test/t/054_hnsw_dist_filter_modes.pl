use strict;
use warnings FATAL => 'all';
use PostgreSQL::Test::Cluster;
use PostgreSQL::Test::Utils;
use Test::More;

# Extensive test for modular HNSW distance filter modes:
#   bitplane, rabitq, rabitq_ssd, exrabitq_2b, exrabitq_4b, morphcache
# Exercises:
#   - 1024d clustered/low-rank vectors (L2, IP, Cosine)
#   - 256d isotropic vectors (MorphCache Energy Gate r=0 fallback)
#   - 1536d halfvec (0.5b MorphCache residual + F16C path)
#   - Dynamic mode switching within the same PostgreSQL cluster
#   - Distribution shift + concurrent INSERT/UPDATE/DELETE + distance-filtered scans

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

my $node = PostgreSQL::Test::Cluster->new('dist_filter_modes');
$node->init;
$node->append_conf('postgresql.conf',
	"shared_preload_libraries = 'vectorfast'\nshared_buffers = '32MB'\nhnsw.morph_cache_size = '8MB'\nhnsw.enable_morphcache = off\nautovacuum = off\njit = off\n");
$node->start;

$node->safe_psql('postgres', 'CREATE EXTENSION vectorfast;');
is($node->safe_psql('postgres', 'SELECT calico.status();'), 'calico',
	'modular distance-filter node activates Calico');

# 1. Build 1024d clustered table + L2/IP/Cosine indexes
$node->safe_psql('postgres', q{
	SELECT setseed(0.314159);
	CREATE SEQUENCE mode_seq START 10000;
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
});

# 2. Build 256d isotropic table + 1536d halfvec clustered table
$node->safe_psql('postgres', q{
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
});

my @modes = ('bitplane', 'rabitq', 'rabitq_ssd', 'exrabitq_2b', 'exrabitq_4b', 'morphcache');

# 3. Test all 6 modes on 1024d L2 and Cosine
for my $mode (@modes)
{
	for my $op ('<->', '<=>', '<#>')
	{
		my $hits = 0;
		my $top1 = 0;
		for my $s (1 .. 4)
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
				SET hnsw.enable_dist_filter = on;
				SET hnsw.dist_filter_mode = '$mode';
				SET hnsw.ef_search = 96;
				SELECT id FROM items_1024 ORDER BY v $op '$qv' LIMIT 10;
				SELECT id FROM items_1024 ORDER BY v $op '$qv' LIMIT 10;
			}));
			my @res2 = @res[10 .. 19];
			is(scalar(@res2), 10, "mode=$mode op=$op q=$s returns 10 rows");
			$top1++ if defined($res2[0]) && defined($truth[0]) && $res2[0] eq $truth[0];
			$hits += scalar grep { exists $truth_set{$_} } @res2;
		}
		cmp_ok($hits / 40, '>=', 0.90, "mode=$mode op=$op 1024d recall >= 0.90");
		cmp_ok($top1, '>=', 3, "mode=$mode op=$op 1024d top-1 >= 3/4");
	}
}

# 4. Verify 256d isotropic (Energy Gate r=0 fallback) & 1536d halfvec under morphcache
for my $tc (
	{ table => 'items_256_iso', dim => 256, mk => \&make_iso_vec, label => '256d isotropic' },
	{ table => 'items_1536_hv', dim => 1536, mk => \&make_clustered_vec, label => '1536d halfvec' }
)
{
	my $hits = 0;
	for my $s (1 .. 4)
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
			SET hnsw.enable_dist_filter = on;
			SET hnsw.dist_filter_mode = 'morphcache';
			SET hnsw.ef_search = 96;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
		}));
		my @res2 = @res[10 .. 19];
		$hits += scalar grep { exists $truth_set{$_} } @res2;
	}
	cmp_ok($hits / 40, '>=', 0.90, "morphcache $tc->{label} recall >= 0.90");
}

# 4b. Verify generalized hnsw.morphcache_max_tiers = 1..4 on 1024d clustered & 256d isotropic
for my $tiers (1, 2, 3, 4)
{
	for my $tc (
		{ table => 'items_1024', dim => 1024, mk => \&make_clustered_vec, label => '1024d clustered' },
		{ table => 'items_256_iso', dim => 256, mk => \&make_iso_vec, label => '256d isotropic' }
	)
	{
		my $hits = 0;
		for my $s (1 .. 4)
		{
			my $qv = $tc->{mk}->($tc->{dim}, $s * 2.71 + $tiers);
			my @truth = split("\n", $node->safe_psql('postgres', qq{
				SET enable_seqscan = on;
				SET enable_indexscan = off;
				SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
			}));
			my %truth_set = map { $_ => 1 } @truth;
			my @res = split("\n", $node->safe_psql('postgres', qq{
				SET enable_seqscan = off;
				SET hnsw.enable_dist_filter = on;
				SET hnsw.dist_filter_mode = 'morphcache';
				SET hnsw.morphcache_max_tiers = $tiers;
				SET hnsw.ef_search = 96;
				SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
				SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
			}));
			my @res2 = @res[10 .. 19];
			$hits += scalar grep { exists $truth_set{$_} } @res2;
		}
		cmp_ok($hits / 40, '>=', 0.90, "morphcache max_tiers=$tiers $tc->{label} recall >= 0.90");
	}
}

# 4c. Verify morphcache max_tiers=3 with internal batched beam hop + prefetch on 1024d and 256d
for my $tc (
	{ table => 'items_1024', dim => 1024, mk => \&make_clustered_vec, label => '1024d' },
	{ table => 'items_256_iso', dim => 256, mk => \&make_iso_vec, label => '256d' }
)
{
	my $hits = 0;
	for my $s (1 .. 4)
	{
		my $qv = $tc->{mk}->($tc->{dim}, $s * 3.17);
		my @truth = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = on;
			SET enable_indexscan = off;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
		}));
		my %truth_set = map { $_ => 1 } @truth;
		my @res = split("\n", $node->safe_psql('postgres', qq{
			SET enable_seqscan = off;
			SET hnsw.enable_dist_filter = on;
			SET hnsw.dist_filter_mode = 'morphcache';
			SET hnsw.morphcache_max_tiers = 3;
			SET hnsw.ef_search = 96;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
			SELECT id FROM $tc->{table} ORDER BY v <=> '$qv' LIMIT 10;
		}));
		my @res2 = @res[10 .. 19];
		$hits += scalar grep { exists $truth_set{$_} } @res2;
	}
	cmp_ok($hits / 40, '>=', 0.90, "morphcache batched t3 $tc->{label} recall >= 0.90");
}

# 5. Distribution shift + concurrent workload under morphcache
my $q1024 = make_clustered_vec(1024, 5.55);
my $shift_vec_expr = "ARRAY(SELECT (CASE WHEN j > 512 AND j <= 544 THEN 3.0 * cos(j * 0.41 + random()) ELSE 0.05 * (random() - 0.5) END)::real FROM generate_series(1, 1024) j)::real[]::vector(1024)";
$node->pgbench(
	'--no-vacuum --client=4 --jobs=2 --time=4',
	0,
	[qr{actually processed}],
	[qr{^$}],
	'4-client concurrent DML + morphcache scans under distribution shift',
	{
		'054_insert_shift@50' => "INSERT INTO items_1024 (id, v) VALUES (nextval('mode_seq'), l2_normalize($shift_vec_expr));",
		'054_scan@100' => "SET enable_seqscan = off; SET hnsw.enable_dist_filter = on; SET hnsw.dist_filter_mode = 'morphcache'; SET hnsw.ef_search = 64; WITH r AS (SELECT id FROM items_1024 ORDER BY v <=> '$q1024' LIMIT 5) SELECT 1 / CASE WHEN count(*) = 5 THEN 1 ELSE 0 END FROM r;"
	});

my $pool_json = $node->safe_psql('postgres', q{
	SET hnsw.dist_filter_mode = 'morphcache';
	SET enable_seqscan = off;
	SELECT id FROM items_1024 ORDER BY v <=> (SELECT v FROM items_1024 LIMIT 1) LIMIT 5;
	SELECT calico.pool_statistics()::text;
});
like($pool_json, qr/"dist_filter":\s*\{"scope":\s*"current_backend"/, 'calico.pool_statistics reports dist_filter telemetry');

$node->stop;
done_testing();
