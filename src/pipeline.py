from typing import Dict

from src.alignment import TruncationDetector
from src.rag_generator import PluralisticRAGGenerator
from src.retrieval import QuranRetriever


class MizanPipeline:
    """Orchestre les 3 étapes de l'Objectif 2 : 2a (retrieval) -> 2b (alignment) -> 2c (RAG)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        confidence_threshold: float = 0.78,
        coverage_threshold: float = 0.85,
    ):
        self.confidence_threshold = confidence_threshold
        self.retriever = QuranRetriever()
        self.detector = TruncationDetector(
            self.retriever.editions, coverage_threshold=coverage_threshold
        )
        self.generator = PluralisticRAGGenerator(model_name=model_name)

    def run(self, quote_fr: str) -> Dict:
        retrieval = self.retriever.identify(
            quote_fr, confidence_threshold=self.confidence_threshold
        )
        alignment = None
        if retrieval["found"]:
            alignment = self.detector.analyze(
                quote_fr, retrieval["surah_ayah"], retrieval["matched_edition"]
            )
        return self.generator.generate(quote_fr, retrieval, alignment)