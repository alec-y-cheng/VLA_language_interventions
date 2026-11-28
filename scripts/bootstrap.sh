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
        local current_revision
        current_revision="$(git -C "${destination}" rev-parse HEAD 2>/dev/null || true)"
        if [[ "${current_revision}" == "${revision}" ]]; then
            echo "${name} is ready at ${revision}."
            return
        fi

        echo "Fetching pinned revision for existing ${name} checkout..."
        git -C "${destination}" fetch --depth 1 origin "${revision}"
        git -C "${destination}" checkout --quiet --detach FETCH_HEAD
        return
    fi

    if [[ -e "${destination}" ]] && [[ -n "$(find "${destination}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "Refusing to replace non-git, non-empty path: ${destination}" >&2
        exit 1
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
