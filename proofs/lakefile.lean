import Lake
open Lake DSL

package kvscope

@[default_target]
lean_lib KvScope

@[default_target]
lean_exe «kvscope-lean» where
  root := `Main
