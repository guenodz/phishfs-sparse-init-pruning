"""Dataset registry: sources, file names and integrity hashes."""
from __future__ import annotations

from dataclasses import dataclass

_UCI = "https://archive.ics.uci.edu/static/public"
_MENDELEY = "https://data.mendeley.com/public-files/datasets"


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    url: str
    filename: str  # name under data/raw/
    sha256: str | None  # hash of the downloaded file; None until recorded
    member: str | None  # file inside the zip, None if the download is not a zip


_PHIUSIIL_URL = f"{_UCI}/967/phiusiil+phishing+url+dataset.zip"

REGISTRY: dict[str, DatasetSpec] = {
    "phiusiil": DatasetSpec("phiusiil", _PHIUSIIL_URL, "phiusiil.zip", "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a", "PhiUSIIL_Phishing_URL_Dataset.csv"),
    # same raw file as phiusiil; the loader additionally drops URLSimilarityIndex
    "phiusiil_nosim": DatasetSpec("phiusiil_nosim", _PHIUSIIL_URL, "phiusiil.zip", "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a", "PhiUSIIL_Phishing_URL_Dataset.csv"),
    "uci_phish": DatasetSpec("uci_phish", f"{_UCI}/327/phishing+websites.zip", "uci_phish.zip", "514f582cb44cba17251baf1d59f64cddff16efa2b644d091ce8d2a1e8d492940", "Training Dataset.arff"),
    "tan2018": DatasetSpec(
        "tan2018",
        f"{_MENDELEY}/h3cgnj8hft/files/84a399ef-c57e-4ee6-9207-7bffb5ace261/file_downloaded",
        "Phishing_Legitimate_full.arff",
        "052df52c43ce9900cc78f76d54e0e0296697b2c9c57f3ac0fcfa2990852467a9",
        None,
    ),
    "hannousse2021": DatasetSpec(
        "hannousse2021",
        f"{_MENDELEY}/c2gw7fy2j4/files/575316f4-ee1d-453e-a04f-7b950915b61b/file_downloaded",
        "dataset_B_05_2020.csv",
        "21093e2902e5441c86a6daf95e86e7c332046e477fdf109a579d7bd81e586d6c",
        None,
    ),
    "vrbancic2020": DatasetSpec(
        "vrbancic2020",
        f"{_MENDELEY}/72ptz43s9v/files/154607af-0e5d-487d-87e4-c5070b2eb544/file_downloaded",
        "dataset_small.csv",
        "2252b0d69252301880b1c87fe34b4f7fa646edaab67e3fc16f7779245085a492",
        None,
    ),
    # Development datasets (spec 6): non-phishing UCI sets used only to choose the proposed method.
    "dev_spambase": DatasetSpec("dev_spambase", f"{_UCI}/94/spambase.zip", "dev_spambase.zip", "813ac1df8effac70463c09c9c4b11e8803eefcab54771af66150852bcdcd1636", "spambase.data"),
    "dev_ionosphere": DatasetSpec("dev_ionosphere", f"{_UCI}/52/ionosphere.zip", "dev_ionosphere.zip", "4d218ece62756c99659011a13052d06464f13cb2b3d0410ce2aef16de1403860", "ionosphere.data"),
    # the data file inside the zip is Unix-compressed (.Z); loaders._decompress_z decodes it
    "dev_musk": DatasetSpec("dev_musk", f"{_UCI}/75/musk+version+2.zip", "dev_musk.zip", "8bdddb011a201e211974ae584c96b779fac2108516cbfbb511e5fc21437331f4", "clean2.data.Z"),
}
