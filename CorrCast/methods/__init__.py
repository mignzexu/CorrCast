# Copyright (c) CAIRI AI Lab. All rights reserved


from .CorrCast import CorrCast


method_maps = {
    'corrcast': CorrCast,
}

__all__ = ['CorrCast']
