from src.pipeline.orchestrator import ChurnDataPipeline

if __name__ == "__main__":
    pipeline = ChurnDataPipeline()
    pipeline.run()