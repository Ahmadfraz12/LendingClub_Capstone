<?php
declare(strict_types=1);

/**
 * Dependency-free test runner:  php tests/run_tests.php
 * Exit code 0 = all passed, 1 = something failed (used by Docker build and CI).
 */
$root = dirname(__DIR__);
foreach (['ApiException', 'XgbModel', 'Preprocessor', 'Recommender', 'Predictor'] as $class) {
    require_once $root . '/src/' . $class . '.php';
}

$passed = 0;
$failed = 0;

function check(string $name, callable $fn): void
{
    global $passed, $failed;
    try {
        $note = $fn();
        $passed++;
        echo "PASS  $name" . ($note ? "  ($note)" : '') . "\n";
    } catch (Throwable $e) {
        $failed++;
        echo "FAIL  $name: " . $e->getMessage() . "\n";
    }
}

function ensure(bool $condition, string $message = 'assertion failed'): void
{
    if (!$condition) {
        throw new RuntimeException($message);
    }
}

function throwsStatus(callable $fn, int $status): void
{
    try {
        $fn();
    } catch (ApiException $e) {
        ensure($e->status() === $status, "expected HTTP $status, got " . $e->status());
        return;
    }
    throw new RuntimeException("expected ApiException $status, nothing was thrown");
}

$pre = Preprocessor::fromFile($root . '/storage/preprocess.json');
$model = XgbModel::fromFile($root . '/storage/model.json');
$predictor = new Predictor($pre, $model);

$fixturePath = __DIR__ . '/fixtures/parity.json';
$fixtures = is_file($fixturePath) ? json_decode(file_get_contents($fixturePath), true) : null;

check('model and preprocessing files agree on the feature count', function () use ($pre, $model) {
    ensure($model->nFeatures() === count($pre->featureNames()), 'feature count mismatch');
    return $model->nFeatures() . ' features';
});

check('PHP probabilities match the Python model (parity)', function () use ($predictor, $pre, $fixtures) {
    ensure(is_array($fixtures) && count($fixtures) > 0,
        'tests/fixtures/parity.json is missing - run ml/make_parity_fixtures.py first');
    $maxDiff = 0.0;
    foreach ($fixtures as $i => $case) {
        $p = $predictor->probability($case['input']);
        $diff = abs($p - $case['probability']);
        $maxDiff = max($maxDiff, $diff);
        ensure($diff < 1e-5, "case $i: PHP $p vs Python {$case['probability']}");
        if (abs($case['probability'] - $pre->threshold()) > 1e-5) {
            $label = $p >= $pre->threshold() ? 1 : 0;
            ensure($label === $case['prediction'], "case $i: different class");
        }
    }
    return count($fixtures) . ' records, max difference ' . sprintf('%.2e', $maxDiff);
});

$base = $fixtures[0]['input'] ?? [];

check('60-month term triggers the term rule (leading space handled)', function () use ($pre, $base) {
    foreach ([' 60 months', '60 months'] as $term) {
        $text = implode(' ', Recommender::rules(['term' => $term] + $base, $pre->empLengthMap()));
        ensure(str_contains($text, 'Longer-term (60-month)'), "no term advice for '$term'");
    }
});

check('employment under 2 years triggers the employment rule', function () use ($pre) {
    $text = implode(' ', Recommender::rules(['emp_length' => '< 1 year'], $pre->empLengthMap()));
    ensure(str_contains($text, 'Shorter employment history'), 'no employment advice');
    $none = implode(' ', Recommender::rules(['emp_length' => '10+ years'], $pre->empLengthMap()));
    ensure(!str_contains($none, 'Shorter employment history'), 'unexpected employment advice');
});

check('all seven rules fire together for a risky profile', function () use ($pre) {
    $risky = ['dti' => 35, 'fico_range_low' => 660, 'term' => ' 60 months', 'acc_open_past_24mths' => 9,
              'emp_length' => '< 1 year', 'purpose' => 'small_business', 'home_ownership' => 'RENT'];
    $n = count(Recommender::rules($risky, $pre->empLengthMap()));
    ensure($n === 7, "expected 7 recommendations, got $n");
});

check('a safe profile gets the neutral message', function () use ($pre) {
    $safe = ['dti' => 10, 'fico_range_low' => 760, 'term' => ' 36 months', 'acc_open_past_24mths' => 2,
             'emp_length' => '10+ years', 'purpose' => 'other', 'home_ownership' => 'MORTGAGE'];
    $r = Recommender::rules($safe, $pre->empLengthMap());
    ensure($r === [Recommender::NEUTRAL], 'neutral message expected');
});

check('missing fields give HTTP 400', function () use ($predictor, $base) {
    $incomplete = $base;
    unset($incomplete['dti']);
    throwsStatus(fn() => $predictor->predict($incomplete), 400);
});

check('non-numeric number gives HTTP 422', function () use ($predictor, $base) {
    throwsStatus(fn() => $predictor->predict(['dti' => 'abc'] + $base), 422);
});

check('null numbers are imputed and an unknown category is tolerated', function () use ($predictor, $base) {
    $r = $predictor->predict(['dti' => null, 'grade' => 'Z', 'emp_length' => null] + $base);
    ensure(in_array($r['prediction'], ['Default', 'No Default'], true), 'bad prediction label');
    ensure($r['risk_probability'] >= 0.0 && $r['risk_probability'] <= 1.0, 'probability out of range');
});

echo "\n$passed passed, $failed failed\n";
exit($failed > 0 ? 1 : 0);
