"""Update the two built-in presets in an existing PostgreSQL database.

Run once after deploying the updated code:
    python -m scripts.update_default_presets
"""
from sqlalchemy import select

from app.db import SessionLocal
from app.main import DEFAULT_PRESETS
from app.models import Preset


def main() -> None:
    with SessionLocal() as session:
        for values in DEFAULT_PRESETS:
            preset = session.scalar(
                select(Preset).where(Preset.name == values["name"])
            )
            if preset is None:
                session.add(Preset(**values))
                print(f"Created preset: {values['name']}")
                continue

            for field in ("background", "outfit_prompt", "negative_prompt", "params"):
                setattr(preset, field, values[field])
            print(f"Updated preset: {values['name']}")

        session.commit()


if __name__ == "__main__":
    main()
