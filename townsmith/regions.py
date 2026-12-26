"""The regions the model knows. Each one maps to a GeoNames country dump (and, for the UK, an admin-1 code)."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Region:
    code: str                    # our id, used everywhere in the code and data
    name: str
    country: str                 # GeoNames ISO country code
    admin1: Optional[str] = None # GeoNames admin1 code, to split the UK into its nations
    hint: str = ""               # what to listen for, shown in the app
    adjective: str = ""

    @property
    def label(self) -> str:
        return self.name


REGIONS = [
    Region("ENG", "England", "GB", "ENG", "-ham, -ton, -ley, -bury, -worth", "English"),
    Region("SCT", "Scotland", "GB", "SCT", "Kil-, Inver-, Auch-, Bal-, -ie", "Scottish"),
    Region("WLS", "Wales", "GB", "WLS", "Llan-, Aber-, Pen-, -dd-, -ff-, w as a vowel", "Welsh"),
    Region("IRL", "Ireland", "IE", None, "Bally-, Kil-, Drum-, -agh, -een", "Irish"),
    Region("FRA", "France", "FR", None, "Saint-, -ville, -court, -ac, -sur-", "French"),
    Region("DEU", "Germany", "DE", None, "-dorf, -hausen, -heim, -bach, ü/ö/ä", "German"),
    Region("NLD", "Netherlands", "NL", None, "-wijk, -dam, -veen, oo/ee/uu, ij", "Dutch"),
    Region("ITA", "Italy", "IT", None, "vowel endings, -ano, -ello, double consonants", "Italian"),
    Region("ESP", "Spain", "ES", None, "-ejo, -illa, ñ, de la, Villa-", "Spanish"),
    Region("POL", "Poland", "PL", None, "-owo, -ice, sz/cz/rz, ł, ó", "Polish"),
    Region("SWE", "Sweden", "SE", None, "-by, -sjö, -berg, -näs, å/ä/ö", "Swedish"),
    Region("FIN", "Finland", "FI", None, "long vowels, -la, -nen, -järvi, no b/c/f", "Finnish"),
    Region("HUN", "Hungary", "HU", None, "-falva, -háza, sz/gy/cs, ő/ű", "Hungarian"),
    Region("TUR", "Turkey", "TR", None, "-köy, -lı/-li, ç/ş/ğ/ı", "Turkish"),
    Region("JPN", "Japan", "JP", None, "consonant + vowel pairs, -shima, -yama, ō", "Japanese"),
]

BY_CODE = {r.code: r for r in REGIONS}
CODES = [r.code for r in REGIONS]


def region_index(code: str) -> int:
    return CODES.index(code)
