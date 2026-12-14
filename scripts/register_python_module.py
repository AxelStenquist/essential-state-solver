from pathlib import Path
import sys
import sysconfig


def main():

    # Ensure that we are using a virtual environment

    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Activate .venv first")


    # Locate the repository

    root = Path(__file__).resolve().parents[1]

    build_dir = root / "build-release"


    # Verify that the compiled module exists
    # for the current Python version

    suffix = sysconfig.get_config_var("EXT_SUFFIX")

    module = build_dir / f"essential_state{suffix}"

    if not module.is_file():
        raise FileNotFoundError(
            f"Compiled Python module not found: {module}"
        )


    # Register the build directory

    site_packages = Path(
        sysconfig.get_path("purelib")
    )

    pth_file = (
        site_packages / "essential_state_dev.pth"
    )

    pth_file.write_text(
        str(build_dir) + "\n"
    )


    print("Python module successfully registered")

    print(f"Module: {module}")

    print(f"Environment: {sys.prefix}")


if __name__ == "__main__":
    main()