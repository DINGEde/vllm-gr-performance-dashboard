window.setDashboardScenarioOptions = function (select, scenarios, batchSizeFor) {
  const groups = new Map();
  for (const scenario of scenarios) {
    const batch = batchSizeFor(scenario);
    if (!groups.has(batch)) {
      const group = document.createElement("optgroup");
      group.label = `Batch ${batch}`;
      groups.set(batch, group);
    }
    groups.get(batch).append(new Option(scenario.label, scenario.key));
  }
  const orderedGroups = [...groups.keys()].sort((a, b) => a - b).map((batch) => groups.get(batch));
  select.replaceChildren(new Option("All scenarios", "all"), ...orderedGroups);
};
