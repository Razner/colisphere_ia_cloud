from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime,
    model_validator
)


class Demande(BaseModel):

    model_config = ConfigDict(extra="forbid")

    date_demande: AwareDatetime
    creneau_debut: AwareDatetime
    creneau_fin: AwareDatetime

    depot_id: str
    code_postal: str

    poids_kg: float = Field(gt=0)
    distance_km: float = Field(gt=0)

    meteo_zone: str
    indice_congestion: float
    charge_depot_pct: float = Field(ge=0, le=100)

    @model_validator(mode="after")
    def verifier_coherence_dates(self):

        if self.creneau_fin <= self.creneau_debut:
            raise ValueError(
                "La fin du créneau doit être après son début."
            )

        if self.date_demande > self.creneau_debut:
            raise ValueError(
                "La date de demande doit être antérieure "
                "ou égale au début du créneau."
            )

        return self


class Lot(BaseModel):

    model_config = ConfigDict(extra="forbid")

    observations: list[Demande] = Field(
        min_length=1,
        max_length=1000
    )