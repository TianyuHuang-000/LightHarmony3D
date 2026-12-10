#!/usr/bin/env bash
# Download LightBench from its public folder, check every archive against CHECKSUMS.sha256 and extract it.
#
# usage: bash benchmark/download.sh [--scene NAME]... [--all] [--lora | --lora-only] [--keep] [DEST]
#   DEST          folder that receives LightBench/ (default: data, inside the repository)
#   --scene NAME  only this scene (repeatable); default: all six.  The assets archive always comes along.
#   --all         also the emitter test set (3.0 GB), the Gaussians (1.6 GB) and the Blender scene files (3.8 GB)
#   --lora        also the log-luminance LoRA, into checkpoints/ (--lora-only: only the LoRA)
#   --keep        keep the .tar files after extracting them (in DEST/downloads)
#
# Needs bash 4, curl, sha256sum and tar.  Re-running continues an interrupted download and skips archives already extracted.
# The files can also be fetched by hand from the folder: https://unisydneyedu-my.sharepoint.com/:f:/g/personal/thua0588_uni_sydney_edu_au/IgDtytluieczRKI0nRTYc3QyAe2JnsaUYLQ8OT4NnO31lQo
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCENES=() ALL=0 LORA=0 DATA=1 KEEP=0 DEST="$ROOT/data"
while [ $# -gt 0 ]; do
  case "$1" in
    --scene) SCENES+=("$2"); shift 2 ;;
    --all) ALL=1; shift ;;
    --lora) LORA=1; shift ;;
    --lora-only) LORA=1; DATA=0; shift ;;
    --keep) KEEP=1; shift ;;
    -h|--help) awk 'NR > 1 && !/^#/ {exit} NR > 1 {print}' "$0"; exit 0 ;;
    *) DEST="$1"; shift ;;
  esac
done
[ ${#SCENES[@]} -eq 0 ] && SCENES=(s1_bedroom s2_billiards s3_livingroom s4_courtyard s5_park s6_street)

declare -A URL=(
  [LightBench_s1_bedroom.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQAcBDSFKwJHSJskrzUHoQxPAZnqNtOqe4jlmfGA9KWZhdE&download=1"
  [LightBench_s2_billiards.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQCMkdVnd-QtSIY4yWr7K6ZfAXib6X2dowYw97__3icGxLM&download=1"
  [LightBench_s3_livingroom.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQCkZr7n5p3KToz6rOalnuWKAR7H5SqyQJPGsHvdRwZkx20&download=1"
  [LightBench_s4_courtyard.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQDezL93iq74TJIuDSRYLeLTAVfzuGYiEH2T1y1ipENf1vs&download=1"
  [LightBench_s5_park.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQCik6cSYLmzRYrpLk6ITZJwAUm7zRC1zws-2cB97s8UX5U&download=1"
  [LightBench_s6_street.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQD57Ytkebl6R7vubnlxADr5Ab9hR7QFtI30OSJQMCqqyHo&download=1"
  [LightBench_assets.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQA_6ampu0l_SZ6oGPGNdBmhAewFJNseKYvHbn_dZxxQ11E&download=1"
  [LightBench_emitters.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQDKNnrHOoagSpX7slLVEQaeAUIG3w-TOeC1-X2IZDnL9Ho&download=1"
  [LightBench_gaussians.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQAU51OKoYkVTYKZtFuNYOmUAaUHGUwBZWoNQK42Dm2w7c0&download=1"
  [LightBench_sources.tar]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQAOyybLLWTGQaKnGgdwb-GUAUW6C0gt82q8ObGLD5jjkc0&download=1"
  [LightBench_CHECKSUMS.sha256]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQAjBPDdU2hHQr7UB3qJ7sddAdEzD-cQBi4pGAx74Y8YVDs&download=1"
  [klein9b_loghdr_e1b.safetensors]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQDhyZzbISQLTbdxGtt2CnPmATr_c5lwEaWNF7HbysaWEkE&download=1"
  [LoRA_CHECKSUMS.sha256]="https://unisydneyedu-my.sharepoint.com/personal/thua0588_uni_sydney_edu_au/_layouts/15/download.aspx?share=IQBBoaxHpjDUSbU9mMF5LPvaATcPjR_YGjhZ2lxDc8AGp3k&download=1"
)

DL="$DEST/downloads"; mkdir -p "$DL"
get() {   # get <name> <dir>: download one file (resumable), unless it is already complete
  local f="$1" d="$2"
  [ -f "$d/$f" ] && return 0
  echo "downloading $f"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$d/$f.part" "${URL[$f]}"
  mv "$d/$f.part" "$d/$f"
}
check() {  # check <name> <dir> <checksum file>
  ( cd "$2" && grep "  $1\$" "$3" | sha256sum -c --quiet - ) || { echo "checksum mismatch: $1 (delete $2/$1 and run again)"; exit 1; }
}

WANT=()
[ $DATA -eq 1 ] && { get LightBench_CHECKSUMS.sha256 "$DL"; WANT+=(LightBench_assets.tar); }
[ $DATA -eq 1 ] && for s in "${SCENES[@]}"; do
  [ -n "${URL[LightBench_$s.tar]:-}" ] || { echo "unknown scene: $s"; exit 1; }
  WANT+=("LightBench_$s.tar")
done
[ $DATA -eq 1 ] && [ $ALL -eq 1 ] && WANT+=(LightBench_emitters.tar LightBench_gaussians.tar LightBench_sources.tar)

for f in "${WANT[@]+"${WANT[@]}"}"; do
  [ -f "$DL/$f.done" ] && { echo "already extracted: $f"; continue; }
  get "$f" "$DL"
  check "$f" "$DL" LightBench_CHECKSUMS.sha256
  tar -xf "$DL/$f" -C "$DEST"
  touch "$DL/$f.done"
  [ $KEEP -eq 1 ] || rm -f "$DL/$f"
  echo "extracted $f"
done

if [ $LORA -eq 1 ]; then
  C="$ROOT/checkpoints"; mkdir -p "$C"
  get LoRA_CHECKSUMS.sha256 "$DL"
  get klein9b_loghdr_e1b.safetensors "$C"
  ( cd "$C" && sha256sum -c --quiet "$DL/LoRA_CHECKSUMS.sha256" ) || { echo "checksum mismatch: the LoRA"; exit 1; }
  echo "LoRA in $C"
fi
[ $DATA -eq 1 ] && echo "LightBench is in $DEST/LightBench"
exit 0
