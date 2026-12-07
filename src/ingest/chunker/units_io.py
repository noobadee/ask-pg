"""Reading ``units.jsonl`` and selecting subsets for fast iteration."""
 
import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
 
from ingest.chunker.models import Unit, unit_from_record
 
logger = logging.getLogger(__name__)