# PyTorch と scikit-learn で線形回帰を比較する

scikit-learn 付属の糖尿病データ（442件、説明変数10個）を使い、自作の MyLinear、PyTorch の nn.Linear、scikit-learn の LinearRegression を比較します。CPU で実行でき、データの別途ダウンロードは不要です。

## 実行方法

Python 3.12 と uv を使用します。このディレクトリで次のコマンドを実行してください。

```powershell
uv sync --locked
uv run python main.py
uv run pytest -q
uv run ruff check .
```

このPCで uv が PATH にない場合は、上記の uv の代わりに次のように実行できます。

```powershell
..\work\tools\bin\uv.exe run python main.py
..\work\tools\bin\uv.exe run pytest -q
```

既定では results/metrics.json に設定、データ件数、各モデルのテスト平均二乗誤差（MSE）、SGD の各エポックの訓練 MSE を保存します。同じ出力先で再実行すると上書きされます。実験を残す場合は出力先を変えてください。

```powershell
uv run python main.py --seed 42 --epochs 50 --batch-size 32 --learning-rate 0.01 --output results/seed42.json
```

## 比較条件と結果

乱数シードの既定値は 2021 です。元データを訓練309件とテスト133件に分け、説明変数と目的変数を訓練データの平均と標準偏差で標準化します。MSE は標準化後の尺度で、小さいほど予測誤差が小さいことを示します。

| モデル | 学習方法 | テスト MSE（実行例） |
| --- | --- | ---: |
| MyLinear | SGD | 0.432623 |
| nn.Linear | SGD | 0.432623 |
| LinearRegression | 最小二乗法 | 0.420228 |

PyTorch の2モデルには同じ重みとバイアスを設定し、同じ順序でミニバッチを渡します。既定では学習率0.01、バッチサイズ64、25エポックです。訓練 MSE は更新前の各バッチの損失を件数で加重平均します。最小二乗法のモデルは比較用で、SGD と学習方法が異なります。

## 変更点とテスト

- requirements.txt を pyproject.toml と uv.lock に移行し、各関数に型ヒントを追加しました。
- 独自のデータセットを TensorDataset に置き換え、読み込み時の NameError と学習時のテンソルの重複変換を解消しました。
- 標準化でテストデータが混入しないことを外れ値を使って検証します。
- 自作層のバイアスを学習可能なパラメータに修正し、バイアスの有無ごとに出力と勾配を標準層と照合します。
- 端数バッチの平均損失、評価時の MSE、同一環境・同一シードでの再現性も pytest で確認します。

## 出典

[NikiKentr/Pytorch_LinearRegression_SGD](https://github.com/NikiKentr/Pytorch_LinearRegression_SGD/tree/490c8219a7929c9d38d79c1f5e3a6e1f93ae0961) を改修しました。元の MIT ライセンスと著作権表示は [LICENSE](LICENSE) に保持しています。
