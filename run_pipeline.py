"""Uçtan uca Kestirimci Bakım & RUL eğitim ve analiz boru hattını tek komutla çalıştırır."""

from __future__ import annotations

import argparse

from src.config import DEFAULT_SUBSET, VALID_SUBSETS
from src.eda import run_eda
from src.evaluate import run_evaluation
from src.explainability import run_explainability
from src.train_deep import train_all_deep
from src.train_tabular import train_all_tabular


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NASA C-MAPSS Kestirimci Bakım (RUL) Uçtan Uca Boru Hattı"
    )
    parser.add_argument(
        "--subset",
        default=DEFAULT_SUBSET,
        choices=VALID_SUBSETS,
        help="NASA C-MAPSS veri alt kümesi (varsayılan: FD001)",
    )
    parser.add_argument(
        "--skip-deep",
        action="store_true",
        help="Derin öğrenme (PyTorch) aşamasını atla",
    )
    args = parser.parse_args()

    print(f"=== [1/5] EDA ve Sensör Seçimi ({args.subset}) ===")
    run_eda(subset=args.subset)

    print(f"\n=== [2/5] Özellik Mühendisliği ve Tabular Eğitim ({args.subset}) ===")
    train_all_tabular(subset=args.subset)

    if not args.skip_deep:
        print(f"\n=== [3/5] PyTorch GPU Derin Öğrenme Eğitimi ({args.subset}) ===")
        train_all_deep(subset=args.subset)

    print("\n=== [4/5] 6 Modelin Kıyaslanması ve Hata Analizi ===")
    run_evaluation()

    print(f"\n=== [5/5] SHAP Açıklanabilirlik ve Türkçe Kök Neden Analizi ({args.subset}) ===")
    run_explainability(subset=args.subset)

    print("\n[TAMAMLANDI] Canlı demo için:")
    print("  Streamlit: streamlit run app/streamlit_app.py")
    print("  FastAPI  : uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
