import sys

from framework.predictor import Predictor
from framework.uncertainty import UncertaintyEngine
from framework.explainability import ExplainabilityEngine
from framework.risk import RiskEngine
from framework.recommendation import RecommendationEngine
from framework.metrics import MetricsEngine
from framework.frozen_results import FrozenResultsEngine


def main():

    if len(sys.argv) != 2:
        print("Usage: python run_pipeline.py FD001")
        return

    dataset = sys.argv[1]

    predictor = Predictor(dataset)

    frozen_results_engine = FrozenResultsEngine(
    predictor.get_results_dir()
    )

    metrics_engine = MetricsEngine(
    predictor.get_results_dir()
    )

    uncertainty_engine = UncertaintyEngine(
        predictor.get_results_dir()
    )

    explainability_engine = ExplainabilityEngine(
    predictor.get_results_dir()
    )

    risk_engine = RiskEngine(
    predictor.get_results_dir()
    )

    recommendation_engine = RecommendationEngine(
    predictor.get_results_dir()
    )
    print("\n========== PIPELINE ==========")
    print("Dataset     :", dataset)
    print("Train File  :", predictor.get_train_file())
    print("Test File   :", predictor.get_test_file())
    print("RUL File    :", predictor.get_rul_file())
    print("Model File  :", predictor.get_model_path())
    print("Results Dir :", predictor.get_results_dir())
    print("==============================")

    print("\nRunning modules...\n")

    frozen_results_engine.summary()
    metrics_engine.summary()
    uncertainty_engine.summary()
    explainability_engine.summary()
    risk_engine.summary()
    recommendation_engine.summary()

    print("\n========== PIPELINE COMPLETE ==========\n")


if __name__ == "__main__":
    main()