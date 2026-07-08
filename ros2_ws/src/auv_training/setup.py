from setuptools import find_packages, setup

package_name = 'auv_training'  # 使用下划线，ROS2标准

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jacobi',
    maintainer_email='jacobi@todo.todo',
    description='AUV depth control training with DDPG',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'ddpg_node = auv_training.ddpg_node:main',
        ],
    },
)
