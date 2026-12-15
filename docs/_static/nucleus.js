// Keep links to the sections of the previous single-page guide working.
if (document.getElementById("nucleus-documentation")) {
	const sections = new Map([
		["#installation", "guide/installation.html"],
		["#first-program", "tutorials/first-kernel.html"],
		["#library", "api/index.html"],
		["#memory", "api/views.html"],
		["#execution", "api/streams.html"],
		["#images", "api/images.html"],
		["#runtime", "api/runtime.html"],
		["#examples", "guide/examples.html"],
	]);
	const followBookmark = () => {
		const destination = sections.get(location.hash);
		if (destination) location.replace(destination);
	};
	followBookmark();
	window.addEventListener("hashchange", followBookmark);
}

function drawBuffer(figure, values, changed, description) {
	const cells = values.map((value, index) => {
		const cell = document.createElement("li");
		const offset = document.createElement("small");
		offset.textContent = index;
		cell.append(offset, String(value));
		cell.classList.toggle("written", changed(index));
		cell.setAttribute("aria-label", `Index ${index}, value ${value}`);
		return cell;
	});
	figure.querySelector("ol").replaceChildren(...cells);
	figure.querySelector("output").textContent = description;
	figure.hidden = false;
}

const copies = document.getElementById("copy-demo");
if (copies) {
	const steps = copies.querySelectorAll("button");
	function showStep(step) {
		steps.forEach((button, index) => button.setAttribute("aria-pressed", index === step));
		const values = Array(8).fill(-1);
		if (step >= 1) values.splice(2, 3, 4, 8, 15);
		if (step === 2) values.fill(0, 6);

		const descriptions = [
			"Fill all eight elements with the integer −1.",
			"Copy three elements to indices 2–4. Index 5 still holds −1.",
			"Clear the bytes at indices 6 and 7. The other six values stay intact.",
		];
		const written = [() => true, i => i >= 2 && i < 5, i => i >= 6];
		drawBuffer(copies, values, written[step], descriptions[step]);
	}
	steps.forEach((button, index) => button.addEventListener("click", () => showStep(index)));
	showStep(1);
}

const tile = document.getElementById("tile-demo");
if (tile) {
	const column = tile.querySelector("#tile-x");
	const row = tile.querySelector("#tile-y");
	function moveTile() {
		const x = column.valueAsNumber;
		const y = row.valueAsNumber;
		const base = y * 6 + x;
		const grid = Array(24).fill(-1);
		for (let j = 0; j < 2; ++j)
			for (let i = 0; i < 3; ++i)
				grid[base + j * 6 + i] = 10 * j + i;

		drawBuffer(tile, grid, i => grid[i] !== -1,
			`Base offset = ${y} × 6 + ${x} = ${base}. The next row starts at ${base + 6}.`);
	}
	tile.addEventListener("input", moveTile);
	tile.querySelector("button").addEventListener("click", () => {
		column.value = row.value = 1;
		moveTile();
	});
	moveTile();
}
