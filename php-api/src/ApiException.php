<?php
declare(strict_types=1);

/** An error that should be shown to the API client with a specific HTTP status. */
final class ApiException extends RuntimeException
{
    public function __construct(private int $status, string $message)
    {
        parent::__construct($message);
    }

    public function status(): int
    {
        return $this->status;
    }
}
