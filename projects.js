(() => {
    const preview = document.querySelector('#projects .project-preview');
    const projects = [...preview.querySelectorAll('.project')];
    const list = document.createElement('div');
    list.className = 'project-list';

    const buttons = projects.map(project => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = project.className;
        const heading = project.querySelector('h2');
        button.append(...heading.cloneNode(true).children);
        button.addEventListener('click', () => selectProject(project));
        list.append(button);
        return button;
    });

    function selectProject(selected) {
        projects.forEach((project, index) => {
            project.hidden = project !== selected;
            buttons[index].setAttribute('aria-pressed', project === selected);
        });

        // Center the mobile selection without scrolling the homepage vertically.
        if (list.scrollWidth > list.clientWidth) {
            const button = buttons[projects.indexOf(selected)];
            list.scrollLeft = button.offsetLeft - list.offsetLeft - (list.clientWidth - button.offsetWidth) / 2;
        }
    }

    preview.before(list);
    selectProject(preview.querySelector('.hangtime'));
})();
