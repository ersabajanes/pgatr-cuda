FROM mcr.microsoft.com/devcontainers/base:noble

RUN \
  apt update && \
  apt install -y build-essential clang clangd ninja-build cmake libopencv-dev && \
  apt autoremove
