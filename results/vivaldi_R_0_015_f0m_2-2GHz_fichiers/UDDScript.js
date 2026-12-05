
window.onload = function (){
	var rows = document.getElementsByTagName('tr');
	var rowLength = rows.length;
	for ( i =0 ; i < rowLength; ++i ){
		rows[i].onmouseover = hoverRow;
		rows[i].onmouseout = hoverOutRow;
	}
}

function hoverRow(){
	this.className = "hoverClass";
}

function hoverOutRow(){
	this.className = "";
}