#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="${ROOT_DIR}/external"

mkdir -p "${EXTERNAL_DIR}"

clone_repo() {
    local name="$1"
    local url="$2"
    local revision="$3"
    local destination="${EXTERNAL_DIR}/${name}"

    if [[ -d "${destination}/.git" ]]; then
        echo "${name} already exists; skipping."
        return
    fi

    echo "Downloading ${name}..."
    mkdir -p "${destination}"
    git -C "${destination}" init --quiet
    git -C "${destination}" remote add origin "${url}"
    git -C "${destination}" fetch --depth 1 origin "${revision}"
    git -C "${destination}" checkout --quiet --detach FETCH_HEAD
}

clone_repo "openvla" "https://github.com/openvla/openvla.git" "c8f03f48af692657d3060c19588038c7220e9af9"
clone_repo "LIBERO" "https://github.com/Lifelong-Robot-Learning/LIBERO.git" "8f1084e3132a39270c3a13ebe37270a43ece2a01"
clone_repo "LIBERO-Para" "https://github.com/cau-hai-lab/LIBERO-Para.git" "86cfb7b9d214bdc8d7bb4e2e96a4834a37244eec"

echo "External repositories are ready in ${EXTERNAL_DIR}."
