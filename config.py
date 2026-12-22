"""Application configuration for Sort_Memories.

Reads runtime settings from environment variables with safe defaults that
preserve local development behavior while keeping debug mode off outside
explicit development environments.
"""

import os

EXPECTED_FORMAT = {
    'jpg': 'JPEG',
    'jpeg': 'JPEG',
    'png': 'PNG',
}

_TRUTHY = {'1', 'true', 'yes', 'on'}
_FALSY = {'0', 'false', 'no', 'off'}

_ENV_ALIASES = {
    'dev': 'development',
    'development': 'development',
    'local': 'development',
    'test': 'testing',
    'testing': 'testing',
    'prod': 'production',
    'production': 'production',
}


def _env_first(*names):
    """Return the first non-empty environment variable value among names."""
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip() != '':
            return value.strip()
    return None


def _parse_bool(raw, name):
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise ValueError(f'{name} must be a boolean value (true/false, 1/0), got {raw!r}.')


def _env_int(names, default, minimum=1, maximum=None):
    raw = _env_first(*names)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f'{names[0]} must be an integer, got {raw!r}.') from exc
    if value < minimum:
        raise ValueError(f'{names[0]} must be >= {minimum}, got {value}.')
    if maximum is not None and value > maximum:
        raise ValueError(f'{names[0]} must be <= {maximum}, got {value}.')
    return value


def _env_float(names, default, minimum=0.0, exclusive_min=False):
    raw = _env_first(*names)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f'{names[0]} must be a number, got {raw!r}.') from exc
    if exclusive_min and value <= minimum:
        raise ValueError(f'{names[0]} must be > {minimum}, got {value}.')
    if not exclusive_min and value < minimum:
        raise ValueError(f'{names[0]} must be >= {minimum}, got {value}.')
    return value


def _resolve_path(raw, base_dir):
    expanded = os.path.expanduser(raw)
    if os.path.isabs(expanded):
        return os.path.abspath(expanded)
    return os.path.abspath(os.path.join(base_dir, expanded))


def _env_extensions(default):
    raw = _env_first('ALLOWED_EXTENSIONS')
    if raw is None:
        return set(default)
    extensions = {
        part.strip().lstrip('.').lower()
        for part in raw.split(',')
        if part.strip()
    }
    unsupported = extensions - set(EXPECTED_FORMAT)
    if not extensions or unsupported:
        supported = ', '.join(sorted(EXPECTED_FORMAT))
        raise ValueError(
            f'ALLOWED_EXTENSIONS must be a non-empty subset of ({supported}), got {raw!r}.'
        )
    return extensions


class BaseConfig:
    """Default configuration values safe for production and local use."""

    APP_ENV = 'production'
    DEBUG = False
    TESTING = False

    HOST = '127.0.0.1'
    PORT = 5000

    ALLOWED_EXTENSIONS = frozenset(EXPECTED_FORMAT)
    MAX_FILES_PER_REQUEST = 100
    MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MiB per image
    MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200 MiB per request
    MATCH_DISTANCE = 0.5  # lower = stricter face match
    FACE_MIN_MARGIN = 0.0  # required gap between the two closest people
    MAX_DASHBOARD_PHOTOS = 12


class DevelopmentConfig(BaseConfig):
    """Local development defaults with Flask debug mode enabled."""

    APP_ENV = 'development'
    DEBUG = True


class TestingConfig(BaseConfig):
    """Isolated testing defaults with debug mode disabled."""

    APP_ENV = 'testing'
    TESTING = True
    DEBUG = False


class ProductionConfig(BaseConfig):
    """Production defaults with debug mode strictly disabled."""

    APP_ENV = 'production'
    DEBUG = False


CONFIG_BY_ENV = {
    'development': DevelopmentConfig,
    'testing': TestingConfig,
    'production': ProductionConfig,
}


def resolve_app_env(env=None):
    """Normalize the active application environment name."""
    raw = env if env is not None else _env_first('APP_ENV', 'FLASK_ENV')
    if raw is None:
        return 'production'
    normalized = _ENV_ALIASES.get(raw.strip().lower())
    if normalized is None:
        valid = ', '.join(sorted(CONFIG_BY_ENV))
        raise ValueError(f'Unsupported APP_ENV {raw!r}; expected one of: {valid}.')
    return normalized


def load_config(config_override=None):
    """Build a configuration dictionary from environment variables and overrides."""
    explicit_env = _env_first('APP_ENV', 'FLASK_ENV')
    app_env = resolve_app_env(explicit_env)
    base_cls = CONFIG_BY_ENV[app_env]

    base_dir_raw = _env_first('SORT_MEMORIES_BASE_DIR', 'BASE_DIR')
    base_dir = os.path.abspath(os.path.expanduser(base_dir_raw)) if base_dir_raw else os.getcwd()

    saved_raw = _env_first('SAVED_DATA_FOLDER')
    saved_data_folder = (
        _resolve_path(saved_raw, base_dir)
        if saved_raw
        else os.path.join(base_dir, 'saved_data')
    )

    upload_raw = _env_first('UPLOAD_FOLDER')
    upload_folder = (
        _resolve_path(upload_raw, base_dir)
        if upload_raw
        else os.path.join(base_dir, 'uploads')
    )

    upload2_raw = _env_first('UPLOAD_FOLDER_2')
    upload_folder_2 = (
        _resolve_path(upload2_raw, base_dir)
        if upload2_raw
        else os.path.join(base_dir, 'uploads2')
    )

    temp_raw = _env_first('UPLOAD_TEMP_DIR', 'TEMP_DIR')
    upload_temp_dir = _resolve_path(temp_raw, base_dir) if temp_raw else None

    archive_raw = _env_first('ENROLLMENT_ARCHIVE_PATH')
    enrollment_archive_path = (
        _resolve_path(archive_raw, base_dir)
        if archive_raw
        else os.path.join(base_dir, 'enrollment.npz')
    )

    encodings_raw = _env_first('KNOWN_ENCODINGS_PATH')
    known_encodings_path = (
        _resolve_path(encodings_raw, base_dir)
        if encodings_raw
        else os.path.join(base_dir, 'known_encodings.npy')
    )

    labels_raw = _env_first('KNOWN_LABELS_PATH')
    known_labels_path = (
        _resolve_path(labels_raw, base_dir)
        if labels_raw
        else os.path.join(base_dir, 'known_labels.npy')
    )

    debug = base_cls.DEBUG
    if app_env != 'production':
        debug_raw = _env_first('FLASK_DEBUG', 'DEBUG')
        if debug_raw is not None:
            debug = _parse_bool(debug_raw, 'FLASK_DEBUG')
    elif explicit_env is None:
        # When APP_ENV is unset locally, allow explicit FLASK_DEBUG=1 while
        # keeping debug off by default.
        debug_raw = _env_first('FLASK_DEBUG', 'DEBUG')
        if debug_raw is not None:
            debug = _parse_bool(debug_raw, 'FLASK_DEBUG')

    settings = {
        'APP_ENV': app_env,
        'DEBUG': debug,
        'TESTING': base_cls.TESTING,
        'SECRET_KEY': _env_first('SECRET_KEY') or os.urandom(32),
        'HOST': _env_first('HOST', 'FLASK_RUN_HOST') or base_cls.HOST,
        'PORT': _env_int(('PORT', 'FLASK_RUN_PORT'), base_cls.PORT, minimum=1, maximum=65535),
        'BASE_DIR': base_dir,
        'UPLOAD_FOLDER': upload_folder,
        'UPLOAD_FOLDER_2': upload_folder_2,
        'SAVED_DATA_FOLDER': saved_data_folder,
        'UPLOAD_TEMP_DIR': upload_temp_dir,
        'ENROLLMENT_ARCHIVE_PATH': enrollment_archive_path,
        'KNOWN_ENCODINGS_PATH': known_encodings_path,
        'KNOWN_LABELS_PATH': known_labels_path,
        'ALLOWED_EXTENSIONS': _env_extensions(base_cls.ALLOWED_EXTENSIONS),
        'MAX_FILES_PER_REQUEST': _env_int(
            ('MAX_FILES_PER_REQUEST',), base_cls.MAX_FILES_PER_REQUEST, minimum=1
        ),
        'MAX_UPLOAD_SIZE': _env_int(
            ('MAX_UPLOAD_SIZE',), base_cls.MAX_UPLOAD_SIZE, minimum=1
        ),
        'MAX_CONTENT_LENGTH': _env_int(
            ('MAX_CONTENT_LENGTH',), base_cls.MAX_CONTENT_LENGTH, minimum=1
        ),
        'MATCH_DISTANCE': _env_float(
            ('MATCH_DISTANCE', 'FACE_MATCH_TOLERANCE'),
            base_cls.MATCH_DISTANCE,
            minimum=0.0,
            exclusive_min=True,
        ),
        'FACE_MIN_MARGIN': _env_float(
            ('FACE_MIN_MARGIN',), base_cls.FACE_MIN_MARGIN, minimum=0.0
        ),
        'MAX_DASHBOARD_PHOTOS': _env_int(
            ('MAX_DASHBOARD_PHOTOS',), base_cls.MAX_DASHBOARD_PHOTOS, minimum=0
        ),
    }

    if config_override:
        settings.update(config_override)

    return settings
