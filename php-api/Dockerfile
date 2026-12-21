# syntax=docker/dockerfile:1

# ---------- stage 1: base image with Apache + PHP configured ----------
FROM php:8.3-apache AS base
RUN a2enmod headers \
 && sed -ri 's!/var/www/html!/var/www/html/public!g' /etc/apache2/sites-available/000-default.conf
COPY docker/api.conf /etc/apache2/conf-available/zz-api.conf
COPY docker/php.ini /usr/local/etc/php/conf.d/zz-api.ini
RUN a2enconf zz-api

# ---------- stage 2: test gate - the image cannot be built if a test fails ----------
FROM base AS test
WORKDIR /app
COPY src/ src/
COPY storage/ storage/
COPY tests/ tests/
RUN php tests/run_tests.php

# ---------- stage 3: runtime image (only what the API needs) ----------
FROM base AS runtime
WORKDIR /var/www/html
COPY --from=test /app/src ./src
COPY --from=test /app/storage ./storage
COPY public/ ./public/
EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
  CMD php -r "exit(@file_get_contents('http://127.0.0.1/api/health') === false ? 1 : 0);"
