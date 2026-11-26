#!/usr/bin/env bash
# Downloads the build tools listed in config/dependencies.txt into lib/,
# verifies their SHA-256 checksums and unpacks the distribution archives.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
lib="${root}/lib"
manifest="${root}/config/dependencies.txt"
mkdir -p "${lib}"

while read -r file sha url; do
  [[ -z "${file}" || "${file}" == \#* ]] && continue
  target="${lib}/${file}"
  if [[ ! -f "${target}" ]] || ! echo "${sha}  ${target}" | sha256sum --check --status; then
    echo "Downloading ${file}"
    curl --fail --silent --show-error --location --retry 3 --output "${target}.part" "${url}"
    echo "${sha}  ${target}.part" | sha256sum --check --quiet
    mv "${target}.part" "${target}"
  fi
  marker="${target}.extracted"
  if [[ ! -f "${marker}" || "${marker}" -ot "${target}" ]]; then
    case "${file}" in
      *.zip) unzip -q -o "${target}" -d "${lib}" && touch "${marker}" ;;
      *.tgz) tar -xzf "${target}" -C "${lib}" && touch "${marker}" ;;
    esac
  fi
done < "${manifest}"
echo "Dependencies ready in ${lib}"
