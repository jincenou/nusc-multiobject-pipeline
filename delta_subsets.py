"""Restrict a frozen scene version to explicitly requested combinations."""
def select_subsets(bundle, planned):
 if 'requested_subsets' not in bundle:return planned
 available={tuple(sorted(x)) for x in planned};requested=[tuple(sorted(x)) for x in bundle['requested_subsets']]
 if len(requested)!=len(set(requested)) or any(not x or x not in available for x in requested):
  raise ValueError('Invalid or repeated delta subset')
 return [x for x in planned if tuple(sorted(x)) in set(requested)]
