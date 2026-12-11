/** Nodes 2.0: every new Suite node stores the height it is shown with (see keepShownHeight). */
import { app } from "../../scripts/app.js";
import { keepShownHeight } from "./c2c_ui/nodes2.js";

app.registerExtension({
    name: "MiniMaxH3.ShownHeight",
    nodeCreated(node) {
        if (/^(NG|MiniMaxH3_)/.test(node?.comfyClass || "")) keepShownHeight(node);
    },
});
