from src import check_nulls, clean, eda, evaluate, train_models

if __name__ == "__main__":
    for step in (check_nulls, clean, eda, train_models, evaluate):
        print(f"\n===== {step.__name__} =====")
        step.run()
