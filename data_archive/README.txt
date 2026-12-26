raw.tar.xz.part*     raw downloads (data/raw)
processed.tar.part*  processed panels (parquet), same values as used in the analysis

Join and unpack from the repository root (Linux, macOS or Git Bash):
  sha256sum -c SHA256SUMS.txt
  cat raw.tar.xz.part* | tar -xJf - -C data
  cat processed.tar.part* | tar -xf - -C data

Windows Command Prompt:
  copy /b raw.tar.xz.part* raw.tar.xz
  copy /b processed.tar.part* processed.tar
  tar -xf raw.tar.xz -C data
  tar -xf processed.tar -C data
