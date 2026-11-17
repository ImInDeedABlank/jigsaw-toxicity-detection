#!/usr/bin/env bash
# Fresh-runtime bootstrap: download GloVe 6B and extract only the 100d file.
# Run detached:  setsid nohup bash scripts/remote_setup_glove.sh > /content/glove_setup.log 2>&1 < /dev/null &
set -u
mkdir -p /content/glove
cd /content/glove || exit 1
if [ -s glove.6B.100d.txt ]; then
  echo "already present: $(wc -l < glove.6B.100d.txt) vectors"
  touch READY
  exit 0
fi
curl -L --retry 3 --retry-delay 5 -o glove.6B.zip \
  https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip
rc=$?
ls -la glove.6B.zip
if [ "$rc" -ne 0 ]; then echo "DOWNLOAD_FAILED rc=$rc"; exit "$rc"; fi
unzip -o glove.6B.zip glove.6B.100d.txt
ls -la glove.6B.100d.txt
echo "vectors: $(wc -l < glove.6B.100d.txt)"
touch READY
echo GLOVE_READY
