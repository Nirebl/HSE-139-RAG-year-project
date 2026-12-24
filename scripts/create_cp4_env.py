import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
TEMPLATE_PATH = ROOT / ".env.example"


def main() -> None:
    if ENV_PATH.exists():
        raise SystemExit(".env already exists. It was not overwritten.")

    password = secrets.token_hex(24)
    jwt_secret = secrets.token_hex(32)

    database_url = (
        f"postgresql+psycopg://incident:{password}" "@127.0.0.1:55432/incident_auth_dev"
    )

    template = TEMPLATE_PATH.read_text(encoding="utf-8")

    content = (
        template.replace(
            "POSTGRES_PASSWORD=\n",
            f"POSTGRES_PASSWORD={password}\n",
        )
        .replace(
            "DATABASE_URL=\n",
            f"DATABASE_URL={database_url}\n",
        )
        .replace(
            "JWT_SECRET_KEY=\n",
            f"JWT_SECRET_KEY={jwt_secret}\n",
        )
    )

    with ENV_PATH.open("x", encoding="utf-8") as file:
        file.write(content)

    ENV_PATH.chmod(0o600)

    print(".env created successfully")


if __name__ == "__main__":
    main()
