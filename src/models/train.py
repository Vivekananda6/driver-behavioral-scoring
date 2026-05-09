"""
Main training pipeline script
Orchestrates the entire ML workflow
"""

import sys
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import json
import time

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing import prepare_dataset
from src.features.engineering import TelematicsFeatureEngineer
from src.models.trainer import ModelTrainer
from src.evaluation.metrics import ModelEvaluator, generate_performance_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class FullPipeline:
    """Complete ML pipeline for driver behavioral scoring"""

    def __init__(self, data_path: str, output_dir: str = "./models"):
        """Initialize pipeline"""
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        self.preprocessor = None
        self.feature_engineer = None
        self.model_trainer = None
        self.evaluator = None

    def stage_1_data_loading(self) -> bool:
        """Stage 1: Load and preprocess data"""
        logger.info("\n" + "="*80)
        logger.info("STAGE 1: DATA LOADING AND PREPROCESSING")
        logger.info("="*80)
        
        try:
            # Prepare dataset with train/val/test split
            (self.X_train, self.X_val, self.X_test,
             self.y_train, self.y_val, self.y_test) = prepare_dataset(
                self.data_path,
                target_column="behavioral_score",
                test_size=0.2,
                val_size=0.1,
                random_state=42
            )
            
            logger.info(f"✓ Data loaded successfully!")
            logger.info(f"  Train: {self.X_train.shape}")
            logger.info(f"  Val:   {self.X_val.shape}")
            logger.info(f"  Test:  {self.X_test.shape}")
            
            return True
        except Exception as e:
            logger.error(f"✗ Data loading failed: {e}")
            return False

    def stage_2_feature_engineering(self) -> bool:
        """Stage 2: Engineer features"""
        logger.info("\n" + "="*80)
        logger.info("STAGE 2: FEATURE ENGINEERING")
        logger.info("="*80)
        
        try:
            # Combine train and val for feature engineering
            combined_data = pd.concat([
                self.X_train.reset_index(drop=True),
                self.X_val.reset_index(drop=True),
                self.X_test.reset_index(drop=True)
            ]).reset_index(drop=True)
            
            # Add timestamp from original data (if available)
            # This is a simplified approach - in production, maintain proper indices
            
            logger.info("Engineering features...")
            self.feature_engineer = TelematicsFeatureEngineer(combined_data)
            engineered_features = self.feature_engineer.engineer_all_features()
            
            # Split engineered features back
            train_size = len(self.X_train)
            val_size = len(self.X_val)
            
            engineered_train = engineered_features.iloc[:train_size]
            engineered_val = engineered_features.iloc[train_size:train_size+val_size]
            engineered_test = engineered_features.iloc[train_size+val_size:]
            
            # Combine with original features
            self.X_train = pd.concat([self.X_train.reset_index(drop=True), 
                                     engineered_train.reset_index(drop=True)], axis=1)
            self.X_val = pd.concat([self.X_val.reset_index(drop=True), 
                                   engineered_val.reset_index(drop=True)], axis=1)
            self.X_test = pd.concat([self.X_test.reset_index(drop=True), 
                                    engineered_test.reset_index(drop=True)], axis=1)
            
            logger.info(f"✓ Features engineered!")
            logger.info(f"  Original features: {combined_data.shape[1]}")
            logger.info(f"  Engineered features: {engineered_features.shape[1]}")
            logger.info(f"  Total features: {self.X_train.shape[1]}")
            
            return True
        except Exception as e:
            logger.error(f"✗ Feature engineering failed: {e}")
            return False

    def stage_3_model_training(self) -> bool:
        """Stage 3: Train models"""
        logger.info("\n" + "="*80)
        logger.info("STAGE 3: MODEL TRAINING")
        logger.info("="*80)
        
        try:
            self.model_trainer = ModelTrainer(str(self.output_dir))
            
            results = self.model_trainer.train_all_models(
                self.X_train, self.y_train,
                self.X_val, self.y_val
            )
            
            # Save all models
            self.model_trainer.save_all_models()
            
            logger.info("✓ All models trained and saved!")
            
            return True
        except Exception as e:
            logger.error(f"✗ Model training failed: {e}")
            return False

    def stage_4_model_evaluation(self) -> bool:
        """Stage 4: Evaluate models"""
        logger.info("\n" + "="*80)
        logger.info("STAGE 4: MODEL EVALUATION")
        logger.info("="*80)
        
        try:
            self.evaluator = ModelEvaluator(str(self.output_dir / "reports"))
            
            # Evaluate all models on test set
            eval_results = self.evaluator.evaluate_multiple_models(
                self.model_trainer.models,
                self.X_test,
                self.y_test
            )
            
            # Generate performance summary
            performance_df = generate_performance_summary(eval_results)
            
            logger.info("\n" + "="*80)
            logger.info("PERFORMANCE SUMMARY")
            logger.info("="*80)
            logger.info("\n" + performance_df.to_string(index=False))
            
            # Save report
            report = self.evaluator.generate_evaluation_report(
                eval_results,
                output_file="evaluation_report.txt"
            )
            
            logger.info("\n✓ Models evaluated!")
            
            # Save performance summary
            performance_df.to_csv(
                self.output_dir / "reports" / "performance_summary.csv",
                index=False
            )
            
            return True
        except Exception as e:
            logger.error(f"✗ Model evaluation failed: {e}")
            return False

    def stage_5_analysis(self) -> bool:
        """Stage 5: Feature importance and analysis"""
        logger.info("\n" + "="*80)
        logger.info("STAGE 5: FEATURE IMPORTANCE ANALYSIS")
        logger.info("="*80)
        
        try:
            feature_importance_summary = {}
            
            for model_name, model in self.model_trainer.models.items():
                importance = self.evaluator.get_feature_importance(
                    model,
                    self.X_train.columns.tolist(),
                    top_n=20
                )
                
                if importance:
                    feature_importance_summary[model_name] = importance
                    logger.info(f"\n{model_name.upper()} - Top 10 Features:")
                    for i, (feat, imp) in enumerate(list(importance.items())[:10], 1):
                        logger.info(f"  {i:2d}. {feat:<40} {imp:>8.4f}")
            
            # Save feature importance
            importance_path = self.output_dir / "reports" / "feature_importance.json"
            with open(importance_path, "w") as f:
                json.dump(feature_importance_summary, f, indent=2, default=str)
            
            logger.info(f"\n✓ Feature importance analysis complete!")
            
            return True
        except Exception as e:
            logger.error(f"✗ Analysis failed: {e}")
            return False

    def generate_summary_report(self) -> str:
        """Generate comprehensive summary report"""
        logger.info("\n" + "="*80)
        logger.info("PIPELINE COMPLETION SUMMARY")
        logger.info("="*80)
        
        # Get best model
        best_model_name, best_model = self.model_trainer.get_best_model()
        best_metrics = self.model_trainer.training_history[best_model_name]
        
        summary = f"""
{'='*80}
DRIVER BEHAVIORAL SCORING - MODEL TRAINING SUMMARY
{'='*80}

DATASET INFORMATION
{'-'*80}
Training samples:   {len(self.X_train)}
Validation samples: {len(self.X_val)}
Test samples:       {len(self.X_test)}
Total features:     {self.X_train.shape[1]}

TARGET VARIABLE
{'-'*80}
Train - Mean: {self.y_train.mean():.2f}, Std: {self.y_train.std():.2f}
Val   - Mean: {self.y_val.mean():.2f}, Std: {self.y_val.std():.2f}
Test  - Mean: {self.y_test.mean():.2f}, Std: {self.y_test.std():.2f}

BEST MODEL
{'-'*80}
Model:                {best_model_name}
Validation R²:        {best_metrics['val_r2']:.4f}
Training R²:          {best_metrics['train_r2']:.4f}

MODELS TRAINED
{'-'*80}
"""
        
        models_summary = self.model_trainer.get_models_summary()
        for model_name, summary_data in models_summary.items():
            summary += f"{model_name:<25} R² (Val): {summary_data['val_r2']:.4f}\n"
        
        summary += f"""
{'='*80}
MODEL OUTPUTS LOCATION: {self.output_dir}
{'='*80}
"""
        
        # Save summary
        summary_path = self.output_dir / "TRAINING_SUMMARY.txt"
        with open(summary_path, "w") as f:
            f.write(summary)
        
        logger.info(summary)
        return summary

    def run(self) -> bool:
        """Run complete pipeline"""
        logger.info("\n" + "🚀 "*40)
        logger.info("STARTING DRIVER BEHAVIORAL SCORING PIPELINE")
        logger.info("🚀 "*40)
        
        start_time = time.time()
        
        # Execute stages
        stages = [
            ("Data Loading", self.stage_1_data_loading),
            ("Feature Engineering", self.stage_2_feature_engineering),
            ("Model Training", self.stage_3_model_training),
            ("Model Evaluation", self.stage_4_model_evaluation),
            ("Analysis", self.stage_5_analysis),
        ]
        
        for stage_name, stage_func in stages:
            if not stage_func():
                logger.error(f"Pipeline failed at {stage_name} stage")
                return False
        
        # Generate summary
        self.generate_summary_report()
        
        elapsed_time = time.time() - start_time
        logger.info(f"\n✓ Pipeline completed in {elapsed_time:.2f} seconds")
        logger.info(f"All outputs saved to: {self.output_dir}")
        
        return True


def main():
    """Main entry point"""
    # Use sample data if available
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / "data" / "raw" / "sample_telematics_data.csv"
    
    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        logger.info("Please place your telematics data in data/raw/")
        return
    
    # Run pipeline
    pipeline = FullPipeline(str(data_path), str(project_root / "models"))
    success = pipeline.run()
    
    if success:
        logger.info("\n✓ Training complete! Check ./models/ for results")
    else:
        logger.error("\n✗ Training failed!")


if __name__ == "__main__":
    main()
