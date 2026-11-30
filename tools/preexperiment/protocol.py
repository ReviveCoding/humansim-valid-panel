"""Development reference and independently sourced questionnaire, sample and clock metadata."""
from .contracts import ITEMS, digest, require
from .fieldwork import compatibility

DOCUMENTS = {"questionnaire":("item_id","item_wording","recall_period"),
             "recruitment":("population","recruitment","calibration_role","evaluation_role"),
             "weights":("evaluation_weight",),
             "operations":("profile_availability","clock","period_rule")}
PERIOD = "early before registered anchor plus 14 days, late from boundary"


def study_fields(metadata, release):
    require(metadata and metadata.get("study_id")==release,"study metadata identity differs")
    fields={}
    for name,keys in DOCUMENTS.items():
        doc=metadata.get(name,{})
        require(doc.get("source") and doc.get("version"),"missing study metadata source: "+name)
        fields.update({k:doc.get(k) for k in keys})
    return fields


def development_reference(bundle):
    metadata=bundle.get("study_metadata")
    if not metadata:
        return None
    fields=study_fields(metadata,bundle["release"])
    require(fields["item_id"]==ITEMS[bundle["item"]][-1],"development item identifier differs")
    return dict(study_id=bundle["release"],version="development-reference-v1",
                source_metadata=metadata, required=dict(fields,clock="receipt",period_rule=PERIOD),
                development_clock=fields["clock"],development_cutoff=bundle["cutoff"])


def check_independent(reference,reference_hash,bundle,contract):
    require(reference and reference_hash==digest(reference) and contract.get("reference_hash")==reference_hash,
            "missing or changed development reference hash")
    required=reference["required"]
    require(reference["source_metadata"].get("verified_equivalent") is True and
            bundle.get("study_metadata",{}).get("verified_equivalent") is True,"item equivalence unconfirmed")
    observed=study_fields(bundle.get("study_metadata"),bundle["release"])
    require(contract.get("observed")==observed and contract.get("required",required)==required,
            "independent declaration conflicts with source metadata or development reference")
    equivalent=dict(observed)
    if bundle.get("survey_assignment") and contract.get("equivalence"):
        for key,record in contract["equivalence"].items():
            require(key in ("population","recruitment","evaluation_weight","calibration_role","evaluation_role")
                    and record.get("source") and record.get("version") and record.get("justification")
                    and record.get("approved_by_role") and record.get("study_id")==bundle["release"]
                    and record.get("development")==required[key] and record.get("independent")==observed[key],
                    "unsupported or unverified design equivalence: "+key)
            equivalent[key]=required[key]
    result=compatibility(required,equivalent,registration=True)
    require(result["status"]=="comparable","independent specification differs or missing: "+
            ", ".join(result["missing"]+result["differences"]))
    require(observed["clock"]=="receipt" and observed["profile_availability"]=="before_issue" and
            observed["period_rule"]==PERIOD and observed["calibration_role"]!=observed["evaluation_role"],
            "invalid independent protocol")
    return result


def anes_metadata(item, wording=None):
    # A codebook entry is external to the data archive. Leave unavailable text unresolved.
    wording=wording or {}
    if wording:
        require(wording.get("item_id")==ITEMS[item][-1] and wording.get("source") and wording.get("version")
                and wording.get("item_wording") and wording.get("recall_period") and wording.get("verified") is True,
                "a verified ANES questionnaire entry is required")
    return dict(study_id="ANES-20260519",verified_equivalent=bool(wording),
        questionnaire=dict(source=wording.get("source","ANES 2024 item crosswalk, original wording pending"),
            version=wording.get("version","20260519"),item_id=ITEMS[item][-1],item_wording=wording.get("item_wording"),
            recall_period=wording.get("recall_period","preceding 12 months" if item=="contact" else None)),
        recruitment=dict(source="E6_PROTOCOL.md and ANES V240003",version="E6",
            population="2024 ANES fresh cross-sectional recruits",recruitment="ANES fresh components 2 and 3",
            calibration_role="disjoint panel and fresh calibration",evaluation_role="fresh evaluation"),
        weights=dict(source="ANES V240103b",version="20260519",evaluation_weight="fresh post-election survey weight V240103b"),
        operations=dict(source="E6_PROTOCOL.md",version="E6",profile_availability="before_issue",
            clock="survey completion day proxy",period_rule=PERIOD))
