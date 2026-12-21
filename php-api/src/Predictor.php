<?php
declare(strict_types=1);

/** Validate -> preprocess -> XGBoost -> threshold -> recommendations. */
final class Predictor
{
    public const DISCLAIMER = 'Research/teaching prototype only. Not a real credit decision tool.';

    public function __construct(
        private Preprocessor $pre,
        private XgbModel $model
    ) {
    }

    public function predict(array $payload): array
    {
        $this->pre->validate($payload);

        $probability = $this->model->predictProba($this->pre->transform($payload));
        $threshold = $this->pre->threshold();

        return [
            'risk_probability' => round($probability, 4),
            'risk_level' => $probability >= $threshold ? 'High' : 'Low',
            'recommendations' => Recommender::rules($payload, $this->pre->empLengthMap()),
            'prediction' => $probability >= $threshold ? 'Default' : 'No Default',
            'threshold_used' => $threshold,
            'disclaimer' => self::DISCLAIMER,
        ];
    }

    /** Unrounded probability, used by the parity test. */
    public function probability(array $payload): float
    {
        $this->pre->validate($payload);
        return $this->model->predictProba($this->pre->transform($payload));
    }
}
