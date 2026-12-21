<?php
declare(strict_types=1);

/**
 * Turns one borrower record (49 raw fields) into the 154 model features.
 * It repeats, step by step, what ml/preprocess.py did at training time and uses
 * the medians and category lists that were saved from the training data.
 */
final class Preprocessor
{
    private function __construct(private array $cfg)
    {
    }

    public static function fromFile(string $path): self
    {
        $raw = @file_get_contents($path);
        if ($raw === false) {
            throw new RuntimeException("Preprocessing file not found: $path (run ml/export_for_php.py)");
        }
        return new self(json_decode($raw, true, 512, JSON_THROW_ON_ERROR));
    }

    public function threshold(): float
    {
        return (float) $this->cfg['threshold'];
    }

    public function rawColumns(): array
    {
        return $this->cfg['raw_columns'];
    }

    public function featureNames(): array
    {
        return $this->cfg['final_feature_names'];
    }

    public function empLengthMap(): array
    {
        return $this->cfg['emp_length_map'];
    }

    public function schema(): array
    {
        return [
            'raw_columns' => $this->cfg['raw_columns'],
            'categorical_options' => $this->cfg['categories'],
            'numeric_defaults' => $this->cfg['medians'],
        ];
    }

    /** Throws ApiException(400/422) when the request body is not usable. */
    public function validate(array $payload): void
    {
        $missing = array_values(array_filter(
            $this->cfg['raw_columns'],
            fn(string $c): bool => !array_key_exists($c, $payload)
        ));
        if ($missing) {
            throw new ApiException(400, 'Missing required fields: ' . implode(', ', $missing));
        }

        $badNumbers = [];
        foreach (array_keys($this->cfg['medians']) as $col) {
            $v = $payload[$col];
            $ok = $v === null
                || ((is_int($v) || is_float($v)) && is_finite((float) $v))
                || (is_string($v) && is_numeric($v));
            if (!$ok) {
                $badNumbers[] = $col;
            }
        }
        if ($badNumbers) {
            throw new ApiException(422, 'Numeric value required for: ' . implode(', ', $badNumbers));
        }

        $badText = [];
        foreach (array_merge($this->cfg['categorical_columns'], ['emp_length']) as $col) {
            $v = $payload[$col];
            if ($v !== null && !is_string($v)) {
                $badText[] = $col;
            }
        }
        if ($badText) {
            throw new ApiException(422, 'Text value required for: ' . implode(', ', $badText));
        }
    }

    /**
     * @return float[] the 154 features, in training order
     */
    public function transform(array $payload): array
    {
        $features = array_fill_keys($this->cfg['final_feature_names'], 0.0);

        // numeric fields: missing or null -> training median
        foreach ($this->cfg['medians'] as $col => $median) {
            $v = $payload[$col] ?? null;
            $num = ($v !== null && is_numeric($v)) ? (float) $v : (float) $median;
            if (array_key_exists($col, $features)) {
                $features[$col] = $num;
            }
        }

        // employment length: ordinal 0-10, plus a flag when unknown
        $emp = $payload['emp_length'] ?? null;
        $map = $this->cfg['emp_length_map'];
        if (is_string($emp) && array_key_exists($emp, $map)) {
            $features['emp_length_numeric'] = (float) $map[$emp];
            $features['emp_length_missing'] = 0.0;
        } else {
            $features['emp_length_numeric'] = -1.0;
            $features['emp_length_missing'] = 1.0;
        }

        // one-hot encoding with the first category dropped (as in training)
        foreach ($this->cfg['categorical_columns'] as $col) {
            $value = $payload[$col] ?? null;
            foreach (array_slice($this->cfg['categories'][$col], 1) as $category) {
                $name = $col . '_' . $category;
                if (array_key_exists($name, $features)) {
                    $features[$name] = ($value === $category) ? 1.0 : 0.0;
                }
            }
        }

        return array_values($features);
    }
}
