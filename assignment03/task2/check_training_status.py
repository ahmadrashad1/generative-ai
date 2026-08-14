"""Check training status and model availability."""
import sys
from pathlib import Path

def main():
    models_dir = Path("models")
    visualizations_dir = Path("visualizations")
    reports_dir = Path("reports")
    
    print("=" * 60)
    print("Training Status Check")
    print("=" * 60)
    
    # Check for models
    print("\nTrained Models:")
    if models_dir.exists():
        models = list(models_dir.glob("ranking_model_*.pth"))
        if models:
            for model in models:
                size_mb = model.stat().st_size / (1024 * 1024)
                print(f"  [OK] {model.name} ({size_mb:.2f} MB)")
        else:
            print("  [X] No models found. Training may still be in progress.")
    else:
        print("  [X] Models directory not found.")
    
    # Check for visualizations
    print("\nTraining Curves:")
    if visualizations_dir.exists():
        curves = list(visualizations_dir.glob("training_curves_*.png"))
        if curves:
            for curve in curves:
                print(f"  [OK] {curve.name}")
        else:
            print("  [X] No training curves found yet.")
    else:
        print("  [X] Visualizations directory not found.")
    
    # Check for reports
    print("\nEvaluation Reports:")
    if reports_dir.exists():
        reports = list(reports_dir.glob("evaluation_results_*.txt"))
        if reports:
            for report in reports:
                print(f"  [OK] {report.name}")
        else:
            print("  [X] No evaluation reports found yet.")
    else:
        print("  [X] Reports directory not found.")
    
    print("\n" + "=" * 60)
    
    # Recommendations
    if models:
        print("\n[OK] Models are ready! You can launch the web app:")
        print("  streamlit run web_app/app.py")
    else:
        print("\n[!] No models found. Please train a model first:")
        print("  python train.py --embedding bert")
        print("  python train.py --embedding tfidf")
        print("  python train.py --embedding word2vec")

if __name__ == "__main__":
    main()

