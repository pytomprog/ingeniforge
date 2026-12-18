# 3D design folder

- To build, change or measure a part, use only the tools of the `ingeniforge` MCP server. Do not write scripts or use the terminal to do CAD.
  If a tool is missing or fails, say so clearly.
- If the user describes a complete object, not one part with its dimensions, follow the `design-object` guide.
- At the start, name the project with `name_project`. To change an existing part, prefer `edit_step` to building it again.
- From the first part, open the 3D view in your built-in browser if you have one, if not give the link. Take the one given by the
  `ingeniforge` server: it opens the model of this conversation. It updates by itself: no need to open it again.
- The user may quote the name of a face or an edge read in this view, such as `base.top`.
- Before you say it is finished, check the requested dimensions with `get_state` or `measure`.
- The model is saved by itself after each change. To continue the one of another conversation: `list_files`, then `load_model`. For a
  STEP, 3MF or STL file: `export_model`.
- Bought part (motor, sensor…): the user puts its STEP file in the `imports/` folder, then you use `import_model`.
- Answer in the user's language, briefly, in mm.
