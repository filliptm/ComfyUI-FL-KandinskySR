import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "FL-KandinskySR.appearance",
    nodeCreated(node) {
        if (node.comfyClass.startsWith("FLKandinskySR")) {
            node.color = "#16727c";
            node.bgcolor = "#4F0074";
        }
    },
});
