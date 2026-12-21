<?php
declare(strict_types=1);

/**
 * Runs a trained XGBoost (binary:logistic) model exported by ml/export_for_php.py.
 *
 * Each tree is stored as parallel arrays:
 *   l = left child index (-1 marks a leaf)   r = right child index
 *   f = feature index of the split            t = split threshold (or leaf value)
 *   d = 1 if missing values go left
 * XGBoost compares in float32, so both sides of every comparison are rounded
 * to float32 here too, which makes the result match Python.
 */
final class XgbModel
{
    /** @var array<int, array{l: int[], r: int[], f: int[], t: float[], d: int[]}> */
    private array $trees = [];
    private float $baseMargin;
    private int $nFeatures;
    /** @var array<string, mixed> */
    private array $meta;

    public static function fromFile(string $path): self
    {
        $raw = @file_get_contents($path);
        if ($raw === false) {
            throw new RuntimeException("Model file not found: $path (run ml/export_for_php.py)");
        }
        return new self(json_decode($raw, true, 512, JSON_THROW_ON_ERROR));
    }

    /** @param array<string, mixed> $data */
    private function __construct(array $data)
    {
        $this->nFeatures = (int) $data['n_features'];
        $this->baseMargin = (float) $data['base_margin'];
        $this->meta = $data['meta'] ?? [];
        foreach ($data['trees'] as $tree) {
            $tree['t'] = array_map([self::class, 'f32'], $tree['t']);
            $this->trees[] = $tree;
        }
    }

    public static function f32(float $x): float
    {
        return unpack('f', pack('f', $x))[1];
    }

    public function nFeatures(): int
    {
        return $this->nFeatures;
    }

    /** @return array<string, mixed> */
    public function meta(): array
    {
        return $this->meta;
    }

    /** Raw model output (log-odds) for one feature vector. */
    public function margin(array $x): float
    {
        if (count($x) !== $this->nFeatures) {
            throw new InvalidArgumentException(
                'Expected ' . $this->nFeatures . ' features, got ' . count($x)
            );
        }
        $v = array_map([self::class, 'f32'], $x);
        $margin = $this->baseMargin;

        foreach ($this->trees as $tree) {
            $n = 0;
            while ($tree['l'][$n] !== -1) {
                $value = $v[$tree['f'][$n]];
                $goLeft = is_nan($value) ? $tree['d'][$n] === 1 : $value < $tree['t'][$n];
                $n = $goLeft ? $tree['l'][$n] : $tree['r'][$n];
            }
            $margin += $tree['t'][$n];
        }
        return $margin;
    }

    /** Probability of class 1 (default). */
    public function predictProba(array $x): float
    {
        return 1.0 / (1.0 + exp(-$this->margin($x)));
    }
}
