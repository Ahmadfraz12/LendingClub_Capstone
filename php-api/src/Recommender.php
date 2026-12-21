<?php
declare(strict_types=1);

/**
 * Seven rule-based recommendations (see the paper, Table of recommendation rules).
 * The rules read the raw form values, so they work for exactly what the web page sends.
 */
final class Recommender
{
    public const NEUTRAL = "Your profile doesn't show the specific risk factors most strongly associated with "
        . "default in this dataset. The model's prediction may reflect a combination of smaller factors.";

    /**
     * @param array<string, int> $empLengthMap
     * @return string[]
     */
    public static function rules(array $p, array $empLengthMap): array
    {
        $out = [];

        $dti = self::num($p, 'dti');
        if ($dti !== null && $dti > 20) {
            $out[] = 'Your debt-to-income ratio is high. Paying down existing debt before taking on new credit, '
                . 'or increasing income, can lower this ratio and reduce default risk.';
        }

        $fico = self::num($p, 'fico_range_low');
        if ($fico !== null && $fico < 690) {
            $out[] = 'Your credit score is below the typical safe-borrower range. Making on-time payments '
                . 'consistently and reducing credit utilization over the next several months can help raise it '
                . 'before taking on further debt.';
        }

        // the form sends " 60 months" with a leading space, so trim before comparing
        if (trim((string) ($p['term'] ?? '')) === '60 months') {
            $out[] = 'Longer-term (60-month) loans carry roughly double the default rate of 36-month loans in '
                . 'this data. If affordable, a shorter loan term reduces long-term risk exposure, even with a '
                . 'higher monthly payment.';
        }

        $opened = self::num($p, 'acc_open_past_24mths');
        if ($opened !== null && $opened > 5) {
            $out[] = "You've opened several credit accounts in the past 24 months. Slowing down new credit "
                . 'applications can reduce perceived risk and improve your profile over time.';
        }

        // the form sends the text ("< 1 year"), the model uses the number 0-10
        $emp = self::num($p, 'emp_length_numeric');
        if ($emp === null) {
            $label = $p['emp_length'] ?? null;
            $emp = (is_string($label) && isset($empLengthMap[$label])) ? (float) $empLengthMap[$label] : null;
        }
        if ($emp !== null && $emp < 2) {
            $out[] = 'Shorter employment history is associated with somewhat higher default rates. This factor '
                . "naturally improves over time and isn't something to act on directly, but lenders may weigh it "
                . 'alongside other factors.';
        }

        if (($p['purpose'] ?? null) === 'small_business') {
            $out[] = 'Small business loans have the highest default rate of any loan purpose in this data (29.7%). '
                . 'Maintaining a cash reserve for loan payments, separate from business operating funds, may '
                . 'reduce risk of missed payments during slow periods.';
        }

        if (($p['home_ownership'] ?? null) === 'RENT') {
            $out[] = 'Renters show a somewhat higher default rate than homeowners in this data, likely reflecting '
                . "broader financial stability factors rather than renting itself. This isn't directly actionable, "
                . 'but may factor into how lenders assess risk.';
        }

        return $out ?: [self::NEUTRAL];
    }

    private static function num(array $p, string $key): ?float
    {
        $v = $p[$key] ?? null;
        return ($v !== null && is_numeric($v)) ? (float) $v : null;
    }
}
