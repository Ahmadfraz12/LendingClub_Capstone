<?php
declare(strict_types=1);

/**
 * REST API front controller.
 *   GET  /api/health      service status
 *   GET  /api/schema      fields and category options for the web form
 *   GET  /api/model-info  model metadata (for reproducibility)
 *   POST /api/predict     default probability + recommendations
 * CORS origins come from the CORS_ALLOWED_ORIGINS environment variable.
 */

ini_set('display_errors', '0');
error_reporting(E_ALL);

$root = dirname(__DIR__);
foreach (['ApiException', 'XgbModel', 'Preprocessor', 'Recommender', 'Predictor'] as $class) {
    require_once $root . '/src/' . $class . '.php';
}

const MAX_BODY_BYTES = 65536;

function corsHeaders(): array
{
    $allowed = array_values(array_filter(array_map(
        'trim',
        explode(',', getenv('CORS_ALLOWED_ORIGINS') ?: '*')
    )));
    $origin = $_SERVER['HTTP_ORIGIN'] ?? null;

    $headers = [
        'Access-Control-Allow-Methods' => 'GET, POST, OPTIONS',
        'Access-Control-Allow-Headers' => 'Content-Type',
        'Access-Control-Max-Age' => '600',
        'Vary' => 'Origin',
    ];
    if (in_array('*', $allowed, true)) {
        $headers['Access-Control-Allow-Origin'] = '*';
    } elseif ($origin !== null && in_array($origin, $allowed, true)) {
        $headers['Access-Control-Allow-Origin'] = $origin;
    }
    return $headers;
}

function respond(int $status, ?array $body, array $extraHeaders = []): never
{
    http_response_code($status);
    foreach (corsHeaders() + $extraHeaders as $name => $value) {
        header("$name: $value");
    }
    header('X-Content-Type-Options: nosniff');
    header('Cache-Control: no-store');
    if ($body !== null) {
        header('Content-Type: application/json; charset=utf-8');
        echo json_encode($body, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
    }
    exit;
}

function loadPredictor(string $root): array
{
    $pre = Preprocessor::fromFile($root . '/storage/preprocess.json');
    $model = XgbModel::fromFile($root . '/storage/model.json');
    return [new Predictor($pre, $model), $pre, $model];
}

try {
    $method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
    $path = rtrim((string) parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH), '/') ?: '/';

    $routes = [
        '/api/health' => 'GET',
        '/api/schema' => 'GET',
        '/api/model-info' => 'GET',
        '/api/predict' => 'POST',
    ];

    if (!isset($routes[$path])) {
        respond(404, ['error' => 'Not found']);
    }
    if ($method === 'OPTIONS') {
        respond(204, null);                       // CORS preflight
    }
    if ($method !== $routes[$path]) {
        respond(405, ['error' => 'Method not allowed'], ['Allow' => $routes[$path] . ', OPTIONS']);
    }

    switch ($path) {
        case '/api/health':
            respond(200, [
                'status' => 'ok',
                'message' => 'PHP API is running',
                'model_files_present' => is_file($root . '/storage/model.json')
                    && is_file($root . '/storage/preprocess.json'),
            ]);

        case '/api/schema':
            [, $pre] = loadPredictor($root);
            respond(200, $pre->schema());

        case '/api/model-info':
            [, $pre, $model] = loadPredictor($root);
            respond(200, $model->meta() + [
                'threshold' => $pre->threshold(),
                'raw_input_fields' => count($pre->rawColumns()),
            ]);

        case '/api/predict':
            $body = file_get_contents('php://input', false, null, 0, MAX_BODY_BYTES + 1);
            if ($body === false || strlen($body) > MAX_BODY_BYTES) {
                respond(413, ['error' => 'Request body too large']);
            }
            $data = json_decode($body, true);
            if (!is_array($data) || json_last_error() !== JSON_ERROR_NONE) {
                respond(400, ['error' => 'Request body must be a JSON object']);
            }
            [$predictor] = loadPredictor($root);
            respond(200, $predictor->predict($data));
    }
} catch (ApiException $e) {
    respond($e->status(), ['error' => $e->getMessage()]);
} catch (Throwable $e) {
    error_log('[api] ' . $e::class . ': ' . $e->getMessage());
    respond(500, ['error' => 'Internal server error']);
}
