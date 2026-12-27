# Multi-stage hardened OCI build for Hermes Agent (Rust 1.100.1 + React 19 Web Dashboard, non-root runtime).
FROM docker.io/library/rust:1.100.1-slim-trixie@sha256:bdf548b9314415469f081d13981d641e7720fb716ca288af2006993cdf8fd819 AS builder

WORKDIR /src
RUN apt-get update \
    && apt-get install -y --no-install-recommends pkg-config ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY src ./src

RUN cargo build --release --locked --bin hermes \
    && strip target/release/hermes

FROM --platform=$BUILDPLATFORM docker.io/library/node:26.13.1-trixie@sha256:e18c3ccdf7d71619990b0e85639f506e2028a95410999cab24cc373cbd10e0ac AS web-builder

WORKDIR /web
COPY web/package.json web/package-lock.json ./
# The only dependency shipping a lifecycle script is a macOS-only optional
# file watcher, skipped on Linux; the bundler and linters use prebuilt
# platform binaries, so dependency code never runs at install time.
RUN npm ci --ignore-scripts

COPY web/index.html web/tsconfig.json web/vite.config.ts web/biome.json ./
COPY web/public ./public
COPY web/src ./src
RUN npm run build

FROM docker.io/library/debian:trixie-20261104-slim@sha256:a72b4433de1cf7d6bae0c4cee74d0547f58601a643b3375f070c51600d63b6b2 AS runtime
ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.title="hermes" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/lib/hermes /workspace /tmp \
    && chown 65532:65532 /var/lib/hermes /workspace \
    && chmod 1777 /tmp

ENV HERMES_HOME=/var/lib/hermes \
    HERMES_BUNDLED_SKILLS=/usr/share/hermes/skills \
    HERMES_OPTIONAL_SKILLS=/usr/share/hermes/optional-skills \
    HERMES_BUNDLED_LOCALES=/usr/share/hermes/locales \
    HERMES_WEB_DIST_DIR=/usr/share/hermes/web \
    RUST_LOG=hermes=info \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /workspace
COPY --from=builder --chmod=0755 /src/target/release/hermes /usr/local/bin/hermes
# Packaged assets stay root-owned and read-only for the non-root runtime UID,
# so a compromised runtime process cannot modify served web or skill files.
COPY --from=web-builder /web/dist /usr/share/hermes/web
COPY --chmod=0644 SOUL.md cli-config.yaml.example /etc/hermes/
COPY --chown=0:0 skills /usr/share/hermes/skills
COPY --chown=0:0 optional-skills /usr/share/hermes/optional-skills
COPY --chown=0:0 locales /usr/share/hermes/locales
# The non-root runtime UID 65532 must always be able to read the bundled
# skills, optional-skills, locales, and web assets even when the build
# context carries restrictive modes, while the trees stay root-owned
# read-only: a+rX adds read and directory traversal without granting any
# write bit or newly marking plain files executable.
RUN chmod -R a+rX /usr/share/hermes/skills /usr/share/hermes/optional-skills /usr/share/hermes/locales /usr/share/hermes/web

USER 65532:65532
EXPOSE 8642
ENTRYPOINT ["/usr/local/bin/hermes"]
# 0.0.0.0 keeps the gateway reachable through Docker/Kubernetes Services.
# Startup fails closed on this non-loopback bind unless
# HERMES_GATEWAY_BEARER_TOKEN (or HERMES_GATEWAY_BEARER_TOKEN_FILE) is set;
# the default openai provider additionally needs OPENAI_API_KEY. Do not set
# HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1 for an exposed container.
CMD ["gateway", "serve", "--bind", "0.0.0.0", "--port", "8642"]
