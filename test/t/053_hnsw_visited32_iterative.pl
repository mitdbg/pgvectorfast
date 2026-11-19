use strict;
use warnings FATAL => 'all';
use PostgreSQL::Test::Cluster;
use PostgreSQL::Test::Utils;
use Test::More;

# Verify compact 32-bit HnswFastVisited generation wraps, in-place backend
# cache growth across varying ef_search values in a single backend session,
# and batched iterative wave expansion under relaxed/strict ordering.
my $node = PostgreSQL::Test::Cluster->new('visited32_iter');
$node->init;
$node->append_conf('postgresql.conf',
	"shared_preload_libraries = 'vectorfast'\nshared_buffers = '16MB'\njit = off\n");
$node->start;

$node->safe_psql('postgres', 'CREATE EXTENSION vectorfast;');
$node->safe_psql('postgres', q{
	SELECT setseed(0.4242);
	CREATE TABLE vecs (id int4 PRIMARY KEY, tag int4, v vector(32));
	INSERT INTO vecs
	SELECT g, g % 19,
		ARRAY(SELECT (random() * 2.0 - 1.0)::real FROM generate_series(1, 32) WHERE g > 0)
	FROM generate_series(1, 2500) g;
	SET maintenance_work_mem = '64MB';
	CREATE INDEX vecs_hnsw_l2 ON vecs USING hnsw (v vector_l2_ops) WITH (m = 16, ef_construction = 64);
});

my $q1 = '[' . join(',', map { sprintf('%.4f', sin($_ * 0.37)) } (1 .. 32)) . ']';
my $q2 = '[' . join(',', map { sprintf('%.4f', cos($_ * 0.53)) } (1 .. 32)) . ']';

my $exact_q1 = $node->safe_psql('postgres',
	"SELECT id FROM vecs ORDER BY (v <-> '$q1') + 0, id LIMIT 10;");
my $exact_q2 = $node->safe_psql('postgres',
	"SELECT id FROM vecs ORDER BY (v <-> '$q2') + 0, id LIMIT 10;");

# Single-session multi-query sequence spanning >3 queries per backend (gen32 wrap)
# and escalating ef_search (10 -> 120 -> 10) to exercise in-place rehash & dirty_cap clear.
my $session_res = $node->safe_psql('postgres', qq{
	SET enable_seqscan = off;
	SET hnsw.iterative_scan = off;
	SET hnsw.ef_search = 10;
	SELECT 'A', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q1' LIMIT 10) s) t;
	SELECT 'B', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q2' LIMIT 10) s) t;
	SET hnsw.ef_search = 120;
	SELECT 'C', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q1' LIMIT 10) s) t;
	SELECT 'D', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q2' LIMIT 10) s) t;
	SET hnsw.ef_search = 10;
	SELECT 'E', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q1' LIMIT 10) s) t;
	SELECT 'F', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q2' LIMIT 10) s) t;
	SET hnsw.ef_search = 120;
	SELECT 'G', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q1' LIMIT 10) s) t;
	SELECT 'H', array_agg(id ORDER BY ord) FROM (SELECT id, row_number() OVER () AS ord FROM (SELECT id FROM vecs ORDER BY v <-> '$q2' LIMIT 10) s) t;
});

my @rows = split("\n", $session_res);
is(scalar(@rows), 8, 'eight sequential same-backend queries completed');
for my $idx (0 .. $#rows)
{
	my ($label, $arr) = split(/\|/, $rows[$idx]);
	$arr =~ s/^\{|\}$//g;
	my @got = split(/,/, $arr);
	my %uniq = map { $_ => 1 } @got;
	is(scalar(@got), 10, "query $label returned 10 unique rows");
	is(scalar(keys %uniq), 10, "query $label had no duplicate visited visits");
	if ($idx >= 2 && ($idx % 2) == 0 && $label =~ /^[CG]$/)
	{
		my %exp = map { $_ => 1 } split("\n", $exact_q1);
		my $hits = scalar grep { exists $exp{$_} } @got;
		cmp_ok($hits, '>=', 9, "query $label high-ef recall after gen32 wrap/grow");
	}
	elsif ($label =~ /^[DH]$/)
	{
		my %exp = map { $_ => 1 } split("\n", $exact_q2);
		my $hits = scalar grep { exists $exp{$_} } @got;
		cmp_ok($hits, '>=', 9, "query $label high-ef recall after gen32 wrap/grow");
	}
}

# Iterative filtered scan across selective predicate & HOT/non-HOT updates + VACUUM.
$node->safe_psql('postgres', q{
	UPDATE vecs SET tag = tag WHERE id % 5 = 0;
	VACUUM vecs;
});

for my $mode ('relaxed_order', 'strict_order')
{
	my $iter_res = $node->safe_psql('postgres', qq{
		SET enable_seqscan = off;
		SET hnsw.ef_search = 40;
		SET hnsw.iterative_scan = $mode;
		SET hnsw.max_scan_tuples = 50000;
		SELECT id, v <-> '$q1' AS d FROM vecs WHERE tag = 7 ORDER BY d LIMIT 25;
	});
	my @lines = split("\n", $iter_res);
	is(scalar(@lines), 25, "$mode iterative scan returned all 25 rows");
	my @ids = map { (split(/\|/, $_))[0] } @lines;
	my %uniq = map { $_ => 1 } @ids;
	is(scalar(keys %uniq), 25, "$mode iterative scan returned no duplicates");
}

$node->stop;
done_testing();
