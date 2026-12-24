"""Factual botanical and pathological reference catalog for the 10 tomato leaf classes.

Entries contain established plant pathology descriptions, causal agents, visual symptoms,
and general management guidance. No synthetic model metrics or accuracy claims are stored here.
"""

from __future__ import annotations

from typing import Dict, List


_DISEASE_CATALOG: Dict[str, Dict[str, object]] = {
    "Bacterial Spot": {
        "display_name": "Bacterial Spot",
        "category": "Bacterial",
        "severity": "High",
        "is_healthy": False,
        "pathogen": "Xanthomonas spp. (e.g., X. perforans, X. euvesicatoria, X. gardneri)",
        "description": (
            "A common bacterial disease affecting tomato foliage, stems, and fruit, "
            "especially under warm, humid, and wet conditions. Bacteria enter through "
            "stomata or microscopic wounds caused by wind-driven rain or insect feeding."
        ),
        "symptoms": [
            "Small, dark brown to black water-soaked spots on leaves, often slightly sunken.",
            "Lesions may develop thin yellow halos and coalesce into irregular necrotic patches.",
            "Severely affected leaves turn yellow, dry out, and drop prematurely, exposing fruit to sunscald.",
        ],
        "management": [
            "Use certified disease-free seeds and healthy transplants.",
            "Avoid overhead irrigation and handle plants only when foliage is dry.",
            "Remove infected crop debris and practice crop rotation away from solanaceous hosts.",
        ],
    },
    "Early Blight": {
        "display_name": "Early Blight",
        "category": "Fungal",
        "severity": "Moderate–High",
        "is_healthy": False,
        "pathogen": "Alternaria solani (and related Alternaria species)",
        "description": (
            "A fungal disease that typically begins on older, lower leaves before progressing "
            "upward through the canopy. It thrives in warm temperatures paired with frequent "
            "dew, high humidity, or alternating wet and dry periods."
        ),
        "symptoms": [
            "Dark brown lesions with distinct concentric rings forming a 'bull's-eye' pattern.",
            "Surrounding leaf tissue gradually turns chlorotic (yellow) around expanding spots.",
            "Progressive defoliation starting from the bottom of the plant, reducing vigor and yield.",
        ],
        "management": [
            "Prune lower leaves near the soil line and stake plants to improve airflow.",
            "Apply mulch to reduce soil splash carrying fungal spores onto foliage.",
            "Rotate crops every 2–3 years and remove heavily infected plant residue.",
        ],
    },
    "Healthy": {
        "display_name": "Healthy",
        "category": "Healthy",
        "severity": "None",
        "is_healthy": True,
        "pathogen": "None detected",
        "description": (
            "The leaf exhibits normal tomato foliar morphology without visible lesions, "
            "discoloration, curling, stippling, or mold growth associated with the nine "
            "disease and pest classes covered by this model."
        ),
        "symptoms": [
            "Uniform natural green coloration across the leaf blade and veins.",
            "Intact margins and smooth surface without spots, halos, or necrotic tissue.",
            "Normal leaf expansion with no abnormal upward curling or mosaic mottling.",
        ],
        "management": [
            "Maintain consistent soil moisture at the root zone and avoid wetting foliage.",
            "Monitor both upper and lower leaf surfaces regularly for early pest or lesion signs.",
            "Ensure balanced nutrition, spacing, and airflow to sustain plant resilience.",
        ],
    },
    "Late Blight": {
        "display_name": "Late Blight",
        "category": "Oomycete",
        "severity": "Critical",
        "is_healthy": False,
        "pathogen": "Phytophthora infestans",
        "description": (
            "A rapidly spreading, destructive water-mold (oomycete) disease favored by cool, "
            "damp, and overcast weather. Spores travel readily by wind and splashing rain, "
            "capable of causing extensive foliar collapse within days if unmanaged."
        ),
        "symptoms": [
            "Large, irregular pale green to dark brown or purplish water-soaked blotches.",
            "Lesions often expand rapidly across leaf margins and tips without sharp halos.",
            "In high humidity, a delicate white fuzzy sporulation may appear on the leaf underside.",
        ],
        "management": [
            "Inspect crops frequently during cool, wet weather and isolate symptomatic plants promptly.",
            "Avoid overhead watering and increase spacing for rapid canopy drying.",
            "Remove and properly discard infected foliage rather than composting it.",
        ],
    },
    "Leaf Mold": {
        "display_name": "Leaf Mold",
        "category": "Fungal",
        "severity": "Moderate",
        "is_healthy": False,
        "pathogen": "Passalora fulva (formerly Fulvia fulva / Cladosporium fulvum)",
        "description": (
            "A fungal foliar disease most prevalent in greenhouses, high tunnels, and densely "
            "planted fields where relative humidity remains high and air circulation is limited."
        ),
        "symptoms": [
            "Pale greenish-yellow to bright yellow diffuse patches on the upper leaf surface.",
            "Olive-green to grayish-purple velvety fungal growth on the corresponding underside.",
            "As infection advances, yellow areas turn brown, curl, wither, and die back.",
        ],
        "management": [
            "Reduce relative humidity through ventilation, pruning, and proper plant spacing.",
            "Water early in the day at the base of the plant so foliage stays dry overnight.",
            "Sanitize greenhouse structures and choose resistant tomato cultivars when available.",
        ],
    },
    "Septoria Leaf Spot": {
        "display_name": "Septoria Leaf Spot",
        "category": "Fungal",
        "severity": "Moderate–High",
        "is_healthy": False,
        "pathogen": "Septoria lycopersici",
        "description": (
            "A widespread fungal disease that primarily attacks tomato foliage, starting on "
            "lower leaves after rain or overhead watering splashes overwintering spores from "
            "soil debris onto the plant."
        ),
        "symptoms": [
            "Numerous small, circular spots with dark brown borders and light tan or gray centers.",
            "Tiny black pinpoint fruiting bodies (pycnidia) visible inside mature lesion centers.",
            "Clusters of spots cause leaves to yellow, turn brittle, and drop prematurely.",
        ],
        "management": [
            "Remove infected lower leaves promptly and mulch beneath plants to block soil splash.",
            "Keep tools clean and avoid working among wet foliage to limit spore transfer.",
            "Practice crop rotation and clear all tomato debris after harvest.",
        ],
    },
    "Spider Mites Two-spotted Spider Mite": {
        "display_name": "Two-spotted Spider Mite",
        "category": "Pest Damage",
        "severity": "Moderate",
        "is_healthy": False,
        "pathogen": "Tetranychus urticae (arachnid pest)",
        "description": (
            "Foliar injury caused by tiny sap-feeding two-spotted spider mites that colonize "
            "the undersides of leaves. Outbreaks escalate quickly in hot, dry, dusty conditions "
            "when natural predators are sparse."
        ),
        "symptoms": [
            "Fine yellow or pale white stippling (speckled dots) scattered across upper leaf surfaces.",
            "Bronzed, dull, or dry-looking leaves as feeding damage intensifies.",
            "Fine silk webbing may appear between leaf veins, margins, and petioles under heavy infestation.",
        ],
        "management": [
            "Check leaf undersides regularly with a hand lens during warm, dry weather.",
            "Use gentle water sprays to dislodge mites and reduce dust on foliage.",
            "Encourage beneficial predatory mites and avoid unnecessary broad-spectrum insecticides.",
        ],
    },
    "Target Spot": {
        "display_name": "Target Spot",
        "category": "Fungal",
        "severity": "Moderate",
        "is_healthy": False,
        "pathogen": "Corynespora cassiicola",
        "description": (
            "A fungal disease that produces circular necrotic lesions on leaves, stems, and "
            "fruit in warm, humid growing environments. Early symptoms can visually resemble "
            "Early Blight or Bacterial Spot."
        ),
        "symptoms": [
            "Circular brown spots with subtle concentric rings creating a target-like appearance.",
            "Lesions may display faint yellow halos and expand into larger irregular blighted areas.",
            "Severe infection causes yellowing and premature shedding of lower and mid-canopy leaves.",
        ],
        "management": [
            "Promote air movement through pruning, staking, and wider row spacing.",
            "Avoid prolonged leaf wetness by shifting from overhead to drip irrigation.",
            "Remove fallen infected leaves and rotate crops away from susceptible hosts.",
        ],
    },
    "Tomato Mosaic Virus": {
        "display_name": "Tomato Mosaic Virus",
        "category": "Viral",
        "severity": "High",
        "is_healthy": False,
        "pathogen": "Tomato mosaic virus (ToMV, genus Tobamovirus)",
        "description": (
            "A highly stable, mechanically transmitted plant virus spread easily through "
            "contaminated hands, pruning tools, clothing, seeds, and direct plant contact. "
            "It can persist in dry plant debris and soil for extended periods."
        ),
        "symptoms": [
            "Irregular light green and dark green mottled or mosaic patterns across leaf blades.",
            "Leaf distortion, mild curling, narrowing, or blister-like raised dark green patches.",
            "Potential stunting of plant growth and reduced fruit quality or uneven ripening.",
        ],
        "management": [
            "Wash hands and disinfect pruning tools thoroughly when moving between plants.",
            "Use virus-free certified seed and resistant cultivars whenever available.",
            "Remove and destroy confirmed infected plants to prevent mechanical spread.",
        ],
    },
    "Tomato Yellow Leaf Curl Virus": {
        "display_name": "Tomato Yellow Leaf Curl Virus",
        "category": "Viral",
        "severity": "Critical",
        "is_healthy": False,
        "pathogen": "Tomato yellow leaf curl virus (TYLCV, genus Begomovirus; vector: Bemisia tabaci)",
        "description": (
            "A destructive viral disease transmitted primarily by the silverleaf whitefly "
            "(Bemisia tabaci). It interferes with normal hormonal balance and phloem function, "
            "dramatically affecting plant growth when infection occurs early."
        ),
        "symptoms": [
            "Pronounced upward curling and cupping of leaf margins, often creating a spoon-like shape.",
            "Marked yellowing (chlorosis) along leaf edges and between veins.",
            "Leaves appear smaller, thicker, and leathery; infected plants often become severely stunted.",
        ],
        "management": [
            "Manage whitefly populations using fine insect netting, sticky traps, and monitoring.",
            "Remove symptomatic plants early and control nearby weed hosts that harbor whiteflies.",
            "Select TYLCV-tolerant or resistant tomato varieties in endemic regions.",
        ],
    },
}


def get_disease_info(label: str) -> Dict[str, object]:
    """Return factual disease information for a class label, with a safe fallback."""
    if label in _DISEASE_CATALOG:
        entry = dict(_DISEASE_CATALOG[label])
        entry["label"] = label
        return entry

    # Case-insensitive fallback lookup
    lower_map = {k.lower(): v for k, v in _DISEASE_CATALOG.items()}
    if label.lower() in lower_map:
        entry = dict(lower_map[label.lower()])
        entry["label"] = label
        return entry

    return {
        "label": label,
        "display_name": label,
        "category": "Unclassified",
        "severity": "Unknown",
        "is_healthy": label.strip().lower() == "healthy",
        "pathogen": "Refer to local plant pathology reference.",
        "description": (
            "This class label was loaded directly from class_indices.json without a "
            "pre-authored catalog entry."
        ),
        "symptoms": ["Visual symptom metadata not configured for this label."],
        "management": ["Consult an agricultural extension specialist for guidance."],
    }


def build_disease_list(class_names: List[str]) -> List[Dict[str, object]]:
    """Build an ordered list of disease info records strictly matching class_indices order."""
    items: List[Dict[str, object]] = []
    for idx, label in enumerate(class_names):
        info = get_disease_info(label)
        info["index"] = idx
        items.append(info)
    return items
