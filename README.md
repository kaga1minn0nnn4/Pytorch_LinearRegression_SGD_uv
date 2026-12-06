# PyTorch による線形回帰

[NikiKentr/Pytorch_LinearRegression_SGD](https://github.com/NikiKentr/Pytorch_LinearRegression_SGD/tree/490c8219a7929c9d38d79c1f5e3a6e1f93ae0961) をもとに、uv、型ヒント、pytest を導入した例です。元の [MIT ライセンス](LICENSE) を保持しています。

## 実行方法

uv と Python 3.12 を使用します。リポジトリのルートで次のコマンドを実行してください。

```powershell
uv sync --locked
uv run python main.py
uv run pytest -q
```

scikit-learn 付属の糖尿病データを使い、自作の線形層、PyTorch の標準層、scikit-learn の線形回帰のテスト MSE を端末に表示します。学習条件は main.py の冒頭で変更できます。PyTorch の初期値や学習順は固定していないため、実行ごとに結果が変わります。

## 主な変更

- requirements.txt を pyproject.toml と uv.lock に移行し、pytest と Ruff を開発用の依存関係に分けました。
- データの読み込み、モデル、学習、評価を担当する関数やメソッドに型ヒントを追加しました。
- tests/test_regression.py に、データの分割と対応、バイアスの有無による出力、重みの更新、平均二乗誤差を確認する計6件のテストを追加しました。

元の5ファイル構成を維持し、読み込み漏れ、標準化の順序、バイアスの初期化、平均損失の集計も修正しています。
