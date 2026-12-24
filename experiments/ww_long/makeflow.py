import sys
names=['ettin-decoder-17m','ettin-decoder-32m','Gemstone-256x23','Gemstone-256x23_lr_ablation','Gemstone-256x27','Gemstone-256x27_lr_ablation','Gemstone-384x13','Gemstone-384x13_lr_ablation','ettin-decoder-68m','Gemstone-256x71','Gemstone-256x71_lr_ablation','Gemstone-512x12','Gemstone-512x12_lr_ablation','SmolLM2-135M','ettin-decoder-150m','OpenELM-270M','SmolLM2-360M','ettin-decoder-400m','OpenELM-450M','ettin-decoder-1b','hubble-1b-100b_toks-standard-hf','hubble-1b-500b_toks-standard-hf','OLMo-1B','OLMo-2-0425-1B']
def flow(tag,models,workers=8,extra='',bos=False):
    text="""name: WeightWatcher long pretraining ~TAG
on:
  push:
    branches: [experiment/ww-long-ladders-20261223]
    paths: ['.github/workflows/ww-long.yml']
permissions:
  contents: read
  actions: read
concurrency:
  group: long-pretraining-one-model
  cancel-in-progress: false
env:
  WW_REF: 8fcfe6d1b358b790921ea4e2d8050686bf1963d6
  PYTHONPATH: ${{ github.workspace }}/vendor/ww
  OMP_NUM_THREADS: '1'
  MKL_NUM_THREADS: '1'
  OPENBLAS_NUM_THREADS: '1'
  NUMEXPR_NUM_THREADS: '1'
  MPLBACKEND: Agg
  HF_HUB_DISABLE_XET: '1'
  HF_HUB_DOWNLOAD_TIMEOUT: '180'
  TOKENIZERS_PARALLELISM: 'false'
  PYTHONUNBUFFERED: '1'
jobs:
  pretraining:
    name: ~TAG checkpoint worker ${{ matrix.i }}
    runs-on: ubuntu-24.04
    timeout-minutes: 150
    strategy:
      fail-fast: false
      matrix:
        i: ~WORKERS
    defaults:
      run:
        working-directory: experiments/ww_long
    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
          sparse-checkout-cone-mode: false
          sparse-checkout: /experiments/ww_long/
      - uses: actions/setup-python@v5
        with:
          python-version: '3.12'
          cache: pip
          cache-dependency-path: experiments/ww_long/requirements.txt
      - uses: actions/checkout@v4
        with:
          repository: CalculatedContent/WeightWatcher
          ref: ${{ env.WW_REF }}
          path: vendor/ww
          sparse-checkout: /weightwatcher/
          sparse-checkout-cone-mode: false
          persist-credentials: false
      - name: Prepare WeightWatcher 0.9.4 and CPU torch
        run: |
          python -m pip install --disable-pip-version-check --retries 5 --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
          python -m pip install --disable-pip-version-check --retries 5 --prefer-binary -r requirements.txt
          python -m pip freeze > environment.txt
"""
    for i,n in enumerate(models):
        if i:text+="""      - name: Wait for every worker to finish ~LAST
        env:
          GH_TOKEN: ${{ github.token }}
        run: python barrier.py ~LAST ~N
""".replace('~LAST',models[i-1])
        text+="""      - name: Measure ~MODEL
        run: |
          mkdir -p out/~MODEL
          cp environment.txt out/~MODEL/
          python measure.py ~MODEL ${{ matrix.i }} ~N ~EXTRA
      - uses: actions/upload-artifact@v4
        with:
          name: ~MODEL-${{ matrix.i }}
          path: experiments/ww_long/out/~MODEL/
          retention-days: 10
          if-no-files-found: error
          overwrite: true
""".replace('~MODEL',n)
    text+="""  collate:
    runs-on: ubuntu-24.04
    needs: pretraining
    if: always()
    steps:
      - uses: actions/download-artifact@v4
        with:
          path: output
      - uses: actions/upload-artifact@v4
        with:
          name: collected-~TAG
          path: output/
          retention-days: 30
          if-no-files-found: error
          overwrite: true
      - name: Report any incomplete evaluations
        run: |
          find output -name '*.error.txt'
          test -z "$(find output -name '*.error.txt' -print -quit)"
          test "$(find output -name 'done-*' | wc -l)" -eq ~TOTAL
"""
    if bos:text=text.replace('python measure.py','python add_bos.py')
    open('run.yml','w').write(text.replace('~WORKERS',str(list(range(workers)))).replace('~TAG',tag).replace('~N',str(workers)).replace('~TOTAL',str(len(models)*workers)).replace('~EXTRA',extra).replace('  \n','\n'))
if __name__=='__main__':
    if sys.argv[1]=='bos':flow('bos',[names[i] for i in (0,1,8,14)],16,bos=True)
    elif sys.argv[1]=="apple":flow("apple",[names[15],names[18]],11,bos=True)
    else:flow(sys.argv[1],names[int(sys.argv[2]):int(sys.argv[3])],int(sys.argv[4]) if len(sys.argv)>4 else 8)
