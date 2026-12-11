class DocumentLeaseLostError(Exception):
    """Raised when a worker no longer owns a document processing lease."""
