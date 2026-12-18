name: Dukascopy 1m Fetcher

on:
  workflow_dispatch:
    inputs:
      mode:
        description: "Çalışma modu"
        required: true
        default: "custom"
        type: choice
        options:
          - custom
          - tier1
          - tier2
          - probe
      custom_pairs:
        description: "mode=custom için virgülle ayrılmış pariteler"
        required: false
        default: "GBPJPY"
        type: string
      workers:
        description: "Paralel bağlantı sayısı (önerilen 16)"
        required: false
        default: "16"
        type: string
      hf_repo:
        description: "Opsiyonel Hugging Face dataset (örn. kullanici/montana-1m). Boşsa GitHub Artifact olarak indirilir."
        required: false
        default: ""
        type: string

jobs:
  probe:
    if: ${{ inputs.mode == 'probe' }}
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - name: Checkout repo
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: python -m pip install --quiet requests numpy pandas pyarrow

      - name: Run Azure IP speed probe
        env:
          WORKERS: ${{ inputs.workers }}
        run: python dukascopy_fetch.py --probe-only --workers "${WORKERS}"

  prepare:
    if: ${{ inputs.mode != 'probe' }}
    runs-on: ubuntu-latest
    outputs:
      pairs: ${{ steps.set.outputs.pairs }}
      shards: ${{ steps.set.outputs.shards }}
    steps:
      - name: Build pair & 6-shard matrix
        id: set
        env:
          MODE: ${{ inputs.mode }}
          CUSTOM: ${{ inputs.custom_pairs }}
        run: |
          python - <<'PY'
          import json, os

          tier1 = ["GBPJPY", "AUDJPY", "CADJPY", "CHFJPY", "EURCHF", "EURAUD", "EURCAD", "GBPAUD", "GBPCAD"]
          tier2 = ["GBPCHF", "EURNZD", "GBPNZD", "NZDJPY", "AUDCAD", "AUDCHF", "AUDNZD", "CADCHF", "NZDCAD", "NZDCHF"]
          ranges = [(2003, 2006), (2007, 2010), (2011, 2014), (2015, 2018), (2019, 2022), (2023, 2026)]

          mode = os.environ["MODE"].strip().lower()
          if mode == "tier1":
              pairs = tier1
          elif mode == "tier2":
              pairs = tier2
          elif mode == "custom":
              pairs = [p.strip().upper() for p in os.environ["CUSTOM"].split(",") if p.strip()]
          else:
              raise ValueError(f"Geçersiz mode={mode}")

          if not pairs:
              raise ValueError("Parite listesi boş!")

          shards = [{"pair": p, "sy": sy, "ey": ey} for p in pairs for sy, ey in ranges]
          with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
              f.write(f"pairs={json.dumps(pairs)}\n")
              f.write(f"shards={json.dumps(shards)}\n")
          print(f"Seçilen pariteler ({len(pairs)}):", pairs, "| Toplam dilim:", len(shards))
          PY

  fetch_shards:
    needs: prepare
    if: ${{ inputs.mode != 'probe' }}
    runs-on: ubuntu-latest
    timeout-minutes: 350
    strategy:
      fail-fast: false
      max-parallel: 18
      matrix:
        item: ${{ fromJson(needs.prepare.outputs.shards) }}
    steps:
      - name: Checkout repo
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: python -m pip install --quiet requests numpy pandas pyarrow

      - name: Fetch raw shard ${{ matrix.item.pair }} (${{ matrix.item.sy }}-${{ matrix.item.ey }})
        env:
          PAIR: ${{ matrix.item.pair }}
          SY: ${{ matrix.item.sy }}
          EY: ${{ matrix.item.ey }}
          WORKERS: ${{ inputs.workers }}
        run: |
          python dukascopy_fetch.py \
            --pairs "${PAIR}" \
            --start-year "${SY}" \
            --end-year "${EY}" \
            --raw-only \
            --no-abort-probe \
            --workers "${WORKERS}" \
            --out-dir ./shard_out \
            --work-dir ./ckpt

      - name: Upload temporary shard artifact
        uses: actions/upload-artifact@v4
        with:
          name: shard-${{ matrix.item.pair }}-${{ matrix.item.sy }}-${{ matrix.item.ey }}
          path: ./shard_out
          retention-days: 2
          if-no-files-found: error

  merge_pairs:
    needs: [prepare, fetch_shards]
    if: ${{ !cancelled() && inputs.mode != 'probe' && (needs.fetch_shards.result == 'success' || needs.fetch_shards.result == 'failure') }}
    runs-on: ubuntu-latest
    timeout-minutes: 60
    strategy:
      fail-fast: false
      max-parallel: 5
      matrix:
        pair: ${{ fromJson(needs.prepare.outputs.pairs) }}
    steps:
      - name: Checkout repo
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: python -m pip install --quiet requests numpy pandas pyarrow huggingface_hub

      - name: Download all shards for ${{ matrix.pair }}
        uses: actions/download-artifact@v4
        with:
          pattern: shard-${{ matrix.pair }}-*
          path: ./shards_in

      - name: Merge, clean and verify ${{ matrix.pair }}
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
          HF_REPO: ${{ inputs.hf_repo }}
          PAIR: ${{ matrix.pair }}
        run: |
          args=(--pairs "${PAIR}" --merge-dir ./shards_in --expected-shards 6 --out-dir ./final_out --work-dir ./final_ckpt)
          if [ -n "${HF_REPO}" ]; then
            args+=(--hf-repo "${HF_REPO}")
          fi
          python dukascopy_fetch.py "${args[@]}"

      - name: Upload final cleaned parquet & report
        if: ${{ inputs.hf_repo == '' }}
        uses: actions/upload-artifact@v4
        with:
          name: dukascopy-${{ matrix.pair }}
          path: |
            ./final_out/${{ matrix.pair }}.parquet
            ./final_ckpt/reports/${{ matrix.pair }}.json
          retention-days: 14
          if-no-files-found: error
