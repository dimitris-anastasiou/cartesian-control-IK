"""Install the Python library and ROS 2 entry point."""

from setuptools import setup


# Register Python modules and the installed ROS package resources.
name = 'cartesian_control'
setup(
    name=name,
    version='0.1.0',
    packages=[name],
    # Keep launch and configuration files under the package share directory.
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/launch', ['launch/cartesian_control.launch.py']),
        ('share/' + name + '/config', ['config/cartesian_control.yaml']),
    ],
    python_requires='>=3.10',
    install_requires=['numpy', 'scipy', 'setuptools'],
    tests_require=['pytest'],
    license='MIT',
    zip_safe=False,
    entry_points={'console_scripts': ['cartesian_control = cartesian_control.node:main']},
)
