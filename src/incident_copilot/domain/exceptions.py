class DomainError(Exception):
    pass


class InvalidInput(DomainError):
    pass


class DuplicateUsername(DomainError):
    pass


class InvalidCredentials(DomainError):
    pass


class PermissionDenied(DomainError):
    pass


class StorageUnavailable(DomainError):
    pass


class SearchUnavailable(DomainError):
    pass
