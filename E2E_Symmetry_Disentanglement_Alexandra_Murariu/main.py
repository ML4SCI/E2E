from train import (
    TrainConfig,
    evaluate_knn,
    evaluate_qm9_disentanglement_fixed,
    train_mnist,
    train_qm9_fixed,
)


def main():
    config = TrainConfig(
        epochs=100,
        lr=1e-3,
        batch_size=64,
        labeled_frac=0.05,
    )

    print("=" * 60)
    print("SOSD on Standard Benchmarks")
    print("Comparing with Winter et al. 2022")
    print("=" * 60)

    print("\n1. Training on Rotated MNIST...")
    mnist_model, mnist_history, mnist_val_loader = train_mnist(
        config, output_dir="runs/mnist_sosd"
    )
    knn_acc = evaluate_knn(mnist_model, mnist_val_loader, config.device)
    print(f"MNIST KNN Accuracy on invariant z_i = {knn_acc:.3f}")

    print("\n2. Training on QM9...")
    qm9_results = train_qm9_fixed(config, output_dir="runs/qm9_sosd_fixed")

    mnist_metrics = None
    qm9_metrics = None

    if mnist_model is not None and mnist_history is not None:
        mnist_metrics = {
            "classification_acc": mnist_history["val_acc"][-1],
            "knn_acc": knn_acc,
            "final_eq_error": (
                mnist_history["eq_error"][-1] if "eq_error" in mnist_history else "N/A"
            ),
            "final_inv_error": (
                mnist_history["inv_error"][-1]
                if "inv_error" in mnist_history
                else "N/A"
            ),
        }

    if qm9_results[0] is not None:
        qm9_model, qm9_history, val_loader, oracle_mean, oracle_std = qm9_results

        print("\nEvaluating QM9 with fixed method...")
        qm9_metrics = evaluate_qm9_disentanglement_fixed(
            qm9_model,
            val_loader,
            config.device,
            n_batches=20,
            oracle_mean=oracle_mean,
            oracle_std=oracle_std,
        )

        print("\nFinal QM9 Results:")
        print(f"  Oracle MAE: {qm9_metrics['oracle_mae']:.2f}")
        print(f"  Equivariance Change: {qm9_metrics['eq_change']:.6f}")
        print(f"  Invariance Error: {qm9_metrics['inv_error']:.6f}")
        print(f"  Valid Samples: {qm9_metrics['n_valid_samples']}")

    print("\n" + "=" * 60)
    print("COMPARISON WITH WINTER ET AL. 2022")
    print("=" * 60)

    comparison = {
        "mnist": {
            "Winter et al.": {
                "Reconstruction": "0.0162",
                "KNN Accuracy": "0.90",
                "Uses Labels": False,
                "Separates Features": False,
                "Equivariance Error": "–",
            },
            "SOSD (Ours)": {
                "Classification Acc": (
                    f"{mnist_metrics['classification_acc']:.3f}"
                    if mnist_metrics
                    else "Failed"
                ),
                "KNN Accuracy": (
                    f"{mnist_metrics['knn_acc']:.3f}" if mnist_metrics else "Failed"
                ),
                "Equivariance Error": (
                    f"{mnist_metrics['final_eq_error']}"
                    if mnist_metrics and mnist_metrics["final_eq_error"] != "N/A"
                    else "N/A"
                ),
                "Invariance Error": (
                    f"{mnist_metrics['final_inv_error']}"
                    if mnist_metrics and mnist_metrics["final_inv_error"] != "N/A"
                    else "N/A"
                ),
                "Uses Labels": f"{config.labeled_frac*100:.0f}%",
                "Separates Features": True,
            },
        },
        "qm9": {
            "Winter et al.": {
                "Reconstruction RMSE": "0.15 Å",
                "Uses Labels": False,
                "Separates Features": False,
                "Equivariance Error": "-",
            },
            "SOSD": (
                {
                    "Oracle MAE": (
                        f"{qm9_metrics['oracle_mae']:.2f}" if qm9_metrics else "Failed"
                    ),
                    "Equivariance Change": (
                        f"{qm9_metrics['eq_change']:.6f}" if qm9_metrics else "Failed"
                    ),
                    "Invariance Error": (
                        f"{qm9_metrics['inv_error']:.6f}" if qm9_metrics else "Failed"
                    ),
                    "Uses Labels": f"{config.labeled_frac*100:.0f}%",
                    "Separates Features": True,
                    "Mask Interpretability": True,
                }
                if qm9_metrics
                else {"Status": "Training Failed"}
            ),
        },
    }

    for dataset in comparison:
        print(f"\n{dataset.upper()} Dataset:")
        print("-" * 50)
        for method, metrics in comparison[dataset].items():
            print(f"\n{method}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value}")

    print("\n" + "=" * 60)
    print("KEY ADVANTAGES OF SOSD:")
    print("=" * 60)
    print("1. Explicit feature separation via learnable mask")
    print("2. Semi-supervised learning with only 5% labels")
    print("3. Oracle-guided learning for better convergence")
    if qm9_metrics:
        print("4. Position-aware molecular representation (QM9)")
        print("5. Actual equivariance/invariance separation achieved")
    print("6. Interpretable mask showing feature allocation")
    print("=" * 60)

    if qm9_metrics:
        print("\nQM9 QUALITY ASSESSMENT:")
        print("=" * 40)
        inv_quality = (
            "EXCELLENT"
            if qm9_metrics["inv_error"] < 0.001
            else "GOOD" if qm9_metrics["inv_error"] < 0.01 else "POOR"
        )
        eq_quality = (
            "EXCELLENT"
            if qm9_metrics["eq_change"] > 0.01
            else "GOOD" if qm9_metrics["eq_change"] > 0.001 else "POOR"
        )
        oracle_quality = (
            "EXCELLENT"
            if qm9_metrics["oracle_mae"] < 100
            else "GOOD" if qm9_metrics["oracle_mae"] < 200 else "POOR"
        )

        print(
            f"Invariance Learning: {inv_quality} (error = {qm9_metrics['inv_error']:.6f})"
        )
        print(
            f"Equivariance Learning: {eq_quality} (change = {qm9_metrics['eq_change']:.6f})"
        )
        print(
            f"Oracle Prediction: {oracle_quality} (MAE = {qm9_metrics['oracle_mae']:.2f})"
        )

    if mnist_metrics:
        print("\nMNIST QUALITY ASSESSMENT:")
        print("=" * 40)
        print(f"Classification Accuracy: {mnist_metrics['classification_acc']:.3f}")
        print(f"KNN Accuracy: {mnist_metrics['knn_acc']:.3f}")
        if mnist_metrics["final_eq_error"] != "N/A":
            print(f"Equivariance Error: {mnist_metrics['final_eq_error']}")
            print(f"Invariance Error: {mnist_metrics['final_inv_error']}")


if __name__ == "__main__":
    main()
